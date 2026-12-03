# ONNX 模型接入说明

本文说明如何在其他软件项目中复用现有眼动异常识别模型，适用于 `Source/plan2_yolo26/` 的 YOLO 推理方案及对应格式的 `model.onnx`。Windows C++ 项目可直接复用 `Yolo26Infer` 类，无需重新训练模型。

模型接收波形渲染后的图像张量。原始眼动数组需要经过下采样、归一化和绘图，再送入 ONNX；这些步骤已经封装在现有 C++ 实现中。

## 1. 确定模型版本

仓库中存在以下两份模型：

- `release/model.onnx`
- `Source/plan2_yolo26/cpp_demo/model.onnx`

两者输入输出格式一致，但文件 SHA256 不同，不能视为完全相同的模型。接入和验收时应固定使用同一份模型，并记录其哈希。

在仓库根目录执行以下 PowerShell 命令可核对版本：

```powershell
Get-FileHash release/model.onnx, Source/plan2_yolo26/cpp_demo/model.onnx
```

## 2. 接口与文件位置

| 文件 | 用途 |
|---|---|
| [yolo26_infer.h](../Source/plan2_yolo26/cpp_demo/yolo26_infer.h) | 对外接口和结果结构 |
| [yolo26_infer.cpp](../Source/plan2_yolo26/cpp_demo/yolo26_infer.cpp) | 预处理、模型加载、推理和结果解码 |
| [main.cpp](../Source/plan2_yolo26/cpp_demo/main.cpp) | 文件推理调用示例 |
| [build.bat](../Source/plan2_yolo26/cpp_demo/build.bat) | Windows C++ 编译脚本 |
| `Source/plan2_yolo26/cpp_demo/include/` | ONNX Runtime 编译头文件 |
| `model.onnx` | 部署使用的模型 |
| `onnxruntime.dll` | ONNX 推理运行库 |

主要接口如下：

```cpp
bool loadModel(const char* model_path);

std::vector<Detection> detectWindow(
    const std::vector<float>& window,
    float threshold = 0.15f
);
```

`loadModel()` 在初始化阶段调用一次，后续复用对象。`detectWindow()` 每次接收一个通道连续的 1024 个原始采样点。X、Y 通道分别调用，不要拼成一个窗口。

结果结构：

```cpp
struct Detection {
    int start;     // 窗口内起始采样点，包含端点
    int end;       // 窗口内结束采样点，包含端点
    int class_id;  // 固定为 0
    float conf;    // 置信度
};
```

`start/end` 范围为 0～1023，单位为采样点，不是秒。模型只有一个 `wave` 类别，表示训练所定义的异常波形区间，当前接口不区分眼震亚型。

## 3. Windows C++ 项目接入

1. 将 `yolo26_infer.h` 和 `yolo26_infer.cpp` 加入项目，并编译该 `.cpp`。
2. 将 `cpp_demo/include/` 加入头文件搜索路径。
3. 使用与现有构建脚本一致的 C++17 和 Windows x64 配置。
4. 将匹配的 `onnxruntime.dll` 放到宿主 EXE 所在目录。
5. 将选定的模型部署到可读取路径，通过 `loadModel()` 传入路径。

当前实现动态加载 ONNX Runtime，不需要链接其导入 `.lib`。DLL 搜索位置是宿主 EXE 所在目录；模型可以传入绝对路径。

下面是单窗口调用示例。`leftXWindow`、`leftYWindow` 和 `timestamps` 由业务程序提供，`offset` 是窗口在完整数据中的起点。

```cpp
#include "yolo26_infer.h"
#include <stdexcept>

// 初始化一次，后续复用 detector
Yolo26Infer detector;
if (!detector.loadModel("model.onnx")) {
    throw std::runtime_error("模型加载失败");
}

// 两个数组各包含连续的 1024 个原始采样点
auto xResults = detector.detectWindow(leftXWindow, 0.20f);
auto yResults = detector.detectWindow(leftYWindow, 0.20f);

for (const auto& d : xResults) {
    const auto globalStart = offset + d.start;
    const auto globalEnd = offset + d.end;
    const double startTime = timestamps[globalStart];
    const double endTime = timestamps[globalEnd];
    // 将区间及 d.conf 交给业务层显示或保存
}
```

示例阈值 `0.20` 是可调整参数，应通过目标项目的数据验证后确定。

## 4. 整段数据与实时数据处理

处理流程：

```text
原始 X、Y 波形
  → 每个通道截取 1024 点窗口
  → 分别调用 detectWindow()
  → 窗口内索引加上窗口起点
  → 汇总重叠区间
  → 根据时间戳输出起止时间
```

现有 `run()` 方法演示了整段数据的处理方式：默认滑窗步长为 512 点，即 50% 重叠；每个检测区间覆盖的全局采样点置为 1，最终把连续的 1 转成异常区间。重叠窗口的检测结果取并集，不进行额外的间隙填补。

`run()` 从 `.dat.txt` 文件读取数据，结果可通过 `maskX()`、`maskY()` 获取，也可通过 `saveCsv()` 导出。内存数组接入建议使用 `detectWindow()`，并在业务层实现滑窗和区间汇总。

实时识别时先缓存满 1024 点，再每新增 512 点运行一次。首次检测至少需要积累 `1024 / 采样率` 秒的数据，另加推理耗时。后续重叠窗口可能补充之前的检测结果，应明确业务界面何时将区间视为最终结果。

需要明确以下边界行为：

- 当前实现不足 1024 点时不检测，也不会额外补一个末尾窗口覆盖剩余数据。接入方需要明确尾部窗口或补齐策略，并验证其效果。
- `detectWindow()` 输入超过 1024 点时只使用前 1024 点，调用方应传入准确长度。
- 按现有整段滑窗逻辑，步长必须大于 0；需要连续覆盖时，步长不应超过窗口长度。
- 源码按采样点处理，不自动按采样率重采样。应核对设备采样率与训练数据采样率，必要时统一采样率。
- 时间应优先使用原始时间戳映射；只有已确认等间隔采样时才用采样率换算。

## 5. 直接调用 ONNX 的输入输出约定

读取上述两份模型得到的接口格式如下：

| 项目 | 格式 |
|---|---|
| 输入名称 | `images` |
| 输入类型及形状 | `float32 [1, 3, 128, 512]` |
| 输入布局 | NCHW，RGB，像素值除以 255 |
| 输出名称 | `output0` |
| 输出类型及形状 | `float32 [1, 300, 6]` |
| 每行输出 | `x1, y1, x2, y2, confidence, class_id` |

现有预处理依次执行：

1. 从 1024 点中取索引 `0, 2, 4, ..., 1022`，得到 512 点。
2. 若下采样后的 NaN 超过一半，跳过该窗口。
3. 在这 512 点上计算 min/max 并归一化；恒定波形归一化为 0.5。
4. 按源码规则渲染成白底蓝线的 512×128 RGB 图像。
5. 转成 NCHW float32 张量，像素值除以 255，再执行 ONNX 推理。
6. 按置信度过滤输出，并将水平框坐标映射回原始采样点。

现有解码对水平坐标取整、交换反向端点并裁剪，然后按以下关系映射：

```text
start = x1_pixel * 2
end   = min(1023, (x2_pixel + 1) * 2 - 1)
```

线宽、留白、纵坐标方向、NaN 断线及取整方式均影响输入图像。跨语言重写时应逐项对齐 `drawWave()` 和 `detectWindow()`，并使用相同波形进行结果对照。现有 C++ 解码不额外执行 NMS，应保持与该模型输出约定一致。

## 6. 其他语言和平台

| 目标项目 | 接入方式 |
|---|---|
| Windows C++ | 直接复用现有类 |
| Windows C# | 在现有类外封装 C 接口 DLL，通过 P/Invoke 调用 |
| Python | 复用或移植相同预处理，调用 ONNX Runtime，并对照 C++ 输出 |
| Linux C++ | 保留处理逻辑，调整 Windows 专用的 DLL 加载和路径代码 |

跨语言 DLL 应使用句柄、普通数组、结果缓冲区及明确的释放函数，不直接暴露 `std::vector`。这些包装接口属于待实现的适配层，仓库现有类并未提供该 C ABI。

## 7. 正式接入前需要完成的工作

1. 确定目标语言、操作系统、进程位数，以及离线分析还是实时识别。
2. 固定模型及运行库版本，记录模型哈希。
3. 确定输入数组、时间戳、采样率和缺失数据表达方式。
4. 实现窗口缓存、全局索引映射、区间汇总和尾部处理。
5. 区分错误状态：当前 `detectWindow()` 在未加载模型、输入不足、NaN 过多、推理异常和未检出时都可能返回空列表。正式接口应将运行错误和未检出分开。
6. 用同一模型、数据、阈值和步长，对比目标项目与现有程序的逐点掩码、区间边界及可视化结果。

可在 `release/` 目录运行以下命令生成对照结果，其中输入路径替换为实际文件：

```powershell
.\eyetrack_infer.exe .\model.onnx .\data\sample.dat.txt 0.20 512
```

对照产物为输入文件旁的 `.predictions.csv` 和 `.predictions.csv.segments.txt`。此直接调用示例的阈值和步长已显式指定，避免与批量脚本的默认参数混淆。
