// main.cpp - 命令行入口(演示 yolo26_infer 库的用法)
//
// 编译: 见 build.bat (需 yolo26_infer.cpp + main.cpp)
// 运行: eyetrack_infer.exe <model.onnx> <data.txt> [threshold] [stride]
//   threshold  检测阈值        默认 0.15
//   stride     滑窗步长(原始采样点) 默认 512 (窗口 1024, 50% 重叠)
//
// 输出(生成在输入文件旁):
//   <data.txt>.predictions.csv            逐点 time,Left_X,Left_Y,prediction_X,label_X,prediction_Y,label_Y
//   <data.txt>.predictions.csv.segments.txt   channel,start_time,end_time

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "yolo26_infer.h"

static int countSegments(const std::vector<int>& mask) {
    int c = 0;
    size_t i = 0;
    while (i < mask.size()) {
        if (mask[i] == 1) {
            c++;
            while (i < mask.size() && mask[i] == 1) i++;
        } else {
            i++;
        }
    }
    return c;
}

int main(int argc, char* argv[]) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <model.onnx> <data.txt> [threshold] [stride]\n", argv[0]);
        fprintf(stderr, "  threshold  检测阈值, 默认 0.15\n");
        fprintf(stderr, "  stride     滑窗步长(原始采样点), 默认 512 (窗口 1024)\n");
        return 1;
    }

    Yolo26Infer::Config cfg;
    if (argc >= 4) cfg.threshold = (float)atof(argv[3]);
    if (argc >= 5) cfg.stride = atoi(argv[4]);

    Yolo26Infer infer;
    if (!infer.loadModel(argv[1])) return 1;
    if (!infer.run(argv[2], cfg)) return 1;

    std::string csv_path = std::string(argv[2]) + ".predictions.csv";
    if (!infer.saveCsv(csv_path.c_str())) return 1;

    printf("\nResults:\n");
    printf("  Total points:    %zu\n", infer.size());
    printf("  Left_X: %d segments, %.2f%%\n", countSegments(infer.maskX()),
           100.0f * std::count(infer.maskX().begin(), infer.maskX().end(), 1) / infer.size());
    printf("  Left_Y: %d segments, %.2f%%\n", countSegments(infer.maskY()),
           100.0f * std::count(infer.maskY().begin(), infer.maskY().end(), 1) / infer.size());
    printf("  Output CSV: %s\n", csv_path.c_str());
    printf("  Segments:   %s\n", (csv_path + ".segments.txt").c_str());
    return 0;
}
