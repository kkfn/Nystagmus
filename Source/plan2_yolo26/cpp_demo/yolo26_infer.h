// yolo26_infer.h - 眼动波形异常检测 · 模型推理库
//
// 编译: 本项目用 build.bat; 单独编译时, 编译 yolo26_infer.cpp 需 include 目录里的
//       onnxruntime_cxx_api.h / onnxruntime_ep_c_api.h。
// 运行: 可执行文件同目录放置 onnxruntime.dll 与 model.onnx。
//
// 用法:
//   Yolo26Infer infer;
//   infer.loadModel("model.onnx");
//   std::vector<float> win(1024);                 // 一段 1024 点单通道波形(可含 NaN)
//   auto dets = infer.detectWindow(win, 0.15f);
//   for (auto& d : dets)                          // d: {start, end, class_id=0, conf}
//       printf("%s [%d,%d] conf=%.3f\n", Yolo26Infer::CLASS_NAME, d.start, d.end, d.conf);
//
// 说明: 检测结果定义为 n 段 (start-end, 类别固定 "wave")。
//       start/end 为相对这 1024 点的采样索引 [0,1023](含端点)。
//       detectWindow 内部完成: 下采样 2x -> 归一化 -> 渲染 512x128 -> ONNX -> 框映射回采样点,
//       渲染算法与训练完全一致。

#pragma once

#include <cstddef>
#include <vector>

class Yolo26Infer {
public:
    struct Sample {
        float time, left_x, left_y;
    };

    // 单个检测结果: 窗口内采样点区间 [start, end], 类别固定为 "wave"
    struct Detection {
        int start;     // 起始采样点 [0,1023]
        int end;       // 结束采样点 [0,1023]
        int class_id;  // 类别 id (单类, 固定 0)
        float conf;    // 置信度
    };

    static const char* const CLASS_NAME;  // "wave"

    struct Config {
        float threshold = 0.15f;
        int stride = 512;  // 滑窗步长(原始采样点), 窗口 1024, 50% 重叠
    };

    Yolo26Infer();
    ~Yolo26Infer();
    Yolo26Infer(const Yolo26Infer&) = delete;
    Yolo26Infer& operator=(const Yolo26Infer&) = delete;

    // 加载 end2end ONNX 模型 (输入 [1,3,128,512], 输出 [1,300,6])
    bool loadModel(const char* model_path);

    // ★ 核心接口: 输入 1024 个采样点(单通道, 可含 NaN), 输出该窗口内的检测段
    std::vector<Detection> detectWindow(const std::vector<float>& window,
                                        float threshold = 0.15f);

    // 便捷接口: 直接处理 .dat.txt (逐通道滑窗调用 detectWindow), 结果在 maskX()/maskY()
    bool run(const char* data_path, const Config& cfg);
    bool saveCsv(const char* out_path);

    size_t size() const;
    const std::vector<int>& maskX() const;
    const std::vector<int>& maskY() const;

private:
    struct Impl;
    Impl* impl_;

    void unload();
    bool parseDataFile(const char* path);
};
