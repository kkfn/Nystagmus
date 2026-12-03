// onet1d_infer.cpp - U-Net 1D 眼动波形推理工具
// 使用 ONNX Runtime C++ API (header-only, 无额外 SDK 依赖)
//
// 编译 (MSVC):  cl /EHsc /utf-8 /I. onet1d_infer.cpp /Fe:onet1d_infer.exe
// 运行:        onet1d_infer.exe model.onnx data.txt [threshold] [max_gap]
//
// 参数:
//   threshold  分类阈值       默认 0.5
//   max_gap    闭操作半径     默认 5 (0 = 禁用后处理)

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <cstring>
#include <algorithm>

// 手动初始化 ONNX Runtime C++ API，允许从 DLL 动态加载
#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"

// ============================================================================
// 推理模块
// ============================================================================
class Onet1dInfer {
public:
    struct Sample {
        float time, left_x, left_y;
    };

    struct Result {
        std::vector<Sample> samples;
        std::vector<float> prob_x;   // Left_X 每点概率 [0,1]
        std::vector<float> prob_y;   // Left_Y 每点概率 [0,1]
        std::vector<int> label_x;    // Left_X 二值标签 (0/1)
        std::vector<int> label_y;    // Left_Y 二值标签 (0/1)
        size_t size() const { return samples.size(); }
    };

    struct Config {
        float threshold = 0.5f;  // 分类阈值
        int max_gap = 5;         // 闭操作半径, 0=禁用
    };

    Onet1dInfer() = default;
    ~Onet1dInfer() { unload(); }

    Onet1dInfer(const Onet1dInfer&) = delete;
    Onet1dInfer& operator=(const Onet1dInfer&) = delete;

    // 加载模型, 成功返回 true
    bool loadModel(const char* model_path);

    // 对数据文件推理, 结果写入 result, 成功返回 true
    bool run(const char* data_path, const Config& cfg, Result& result);

    // 保存预测结果为 CSV, 成功返回 true
    bool saveCsv(const Result& result, const char* out_path);

private:
    HMODULE ort_dll_ = nullptr;
    Ort::Env* env_ = nullptr;
    Ort::Session* session_ = nullptr;

    void unload();
    bool parseDataFile(const char* path, std::vector<Sample>& samples);
    std::vector<float> inferChannel(const std::vector<Sample>& samples,
                                    int channel, float mean, float stddev);
    void applyPostProcess(std::vector<int>& labels, int r_erode, int r_dilate);
};

// ----------------------------------------------------------------------------
// 私有: 释放资源
// ----------------------------------------------------------------------------
void Onet1dInfer::unload() {
    delete session_;
    delete env_;
    session_ = nullptr;
    env_ = nullptr;
    if (ort_dll_) {
        FreeLibrary(ort_dll_);
        ort_dll_ = nullptr;
    }
}

// ----------------------------------------------------------------------------
// 加载模型: 动态加载 onnxruntime.dll + 初始化 C++ API + 创建会话
// ----------------------------------------------------------------------------
bool Onet1dInfer::loadModel(const char* model_path) {
    // 1. 从 exe 同目录加载 onnxruntime.dll
    char ort_path[MAX_PATH];
    GetModuleFileNameA(nullptr, ort_path, MAX_PATH);
    char* last_slash = strrchr(ort_path, '\\');
    if (last_slash) *(last_slash + 1) = '\0';
    strcat_s(ort_path, MAX_PATH, "onnxruntime.dll");

    ort_dll_ = LoadLibraryA(ort_path);
    if (!ort_dll_) {
        fprintf(stderr, "Cannot load onnxruntime.dll (expected at: %s)\n", ort_path);
        return false;
    }

    // 2. 通过 C API 入口初始化 C++ API
    auto fnGetApiBase =
        (const OrtApiBase * (*)(void))GetProcAddress(ort_dll_, "OrtGetApiBase");
    if (!fnGetApiBase) {
        fprintf(stderr, "OrtGetApiBase not found in onnxruntime.dll\n");
        unload();
        return false;
    }
    const OrtApiBase* api_base = fnGetApiBase();
    if (!api_base) {
        fprintf(stderr, "OrtGetApiBase returned null\n");
        unload();
        return false;
    }
    Ort::InitApi(api_base->GetApi(ORT_API_VERSION));
    printf("ONNX Runtime loaded, API version: %d\n", ORT_API_VERSION);

    // 3. 创建环境与会话
    try {
        env_ = new Ort::Env(ORT_LOGGING_LEVEL_WARNING, "onet1d");

        // 从内存读取模型, 避免 wchar_t 路径转换
        std::ifstream mf(model_path, std::ios::binary);
        if (!mf) {
            fprintf(stderr, "Cannot open model file: %s\n", model_path);
            unload();
            return false;
        }
        mf.seekg(0, std::ios::end);
        size_t sz = (size_t)mf.tellg();
        mf.seekg(0);
        std::vector<char> buf(sz);
        mf.read(buf.data(), (std::streamsize)sz);

        session_ = new Ort::Session(*env_, buf.data(), sz, Ort::SessionOptions{nullptr});
    } catch (const Ort::Exception& e) {
        fprintf(stderr, "Session creation failed: %s\n", e.what());
        unload();
        return false;
    }
    printf("Model loaded: %s\n", model_path);
    return true;
}

// ----------------------------------------------------------------------------
// 解析数据文件: 跳过文件头, 提取 time/Left_X/Left_Y
// ----------------------------------------------------------------------------
bool Onet1dInfer::parseDataFile(const char* path, std::vector<Sample>& samples) {
    samples.clear();
    std::ifstream f(path);
    if (!f) {
        fprintf(stderr, "Cannot open data file: %s\n", path);
        return false;
    }
    std::string line;
    bool header = false;
    while (std::getline(f, line)) {
        if (!header) {
            if (line.find("\tLeft_X") != std::string::npos) { header = true; continue; }
            continue;
        }
        std::stringstream ss(line);
        std::string token;
        std::vector<std::string> cols;
        while (std::getline(ss, token, '\t')) cols.push_back(token);
        if (cols.size() < 3) continue;
        Sample s;
        s.time   = (float)atof(cols[0].c_str());
        s.left_x = (float)atof(cols[1].c_str());
        s.left_y = (float)atof(cols[2].c_str());
        samples.push_back(s);
    }
    if (samples.empty()) {
        fprintf(stderr, "No data found in: %s\n", path);
        return false;
    }
    return true;
}

// ----------------------------------------------------------------------------
// 单通道滑动窗口推理: 归一化 -> 512窗口 -> sigmoid -> 重叠平均
// channel: 0 = Left_X, 1 = Left_Y
// ----------------------------------------------------------------------------
std::vector<float> Onet1dInfer::inferChannel(const std::vector<Sample>& samples,
                                             int channel,
                                             float mean, float stddev) {
    const size_t N = samples.size();
    const int W = 512, S = 256;

    auto value = [&](size_t i) {
        return (channel == 0) ? samples[i].left_x : samples[i].left_y;
    };

    std::vector<float> preds(N, 0.0f), counts(N, 0.0f);
    std::vector<int64_t> shape = {1, 1, W};
    std::vector<float> input_buf(W);

    Ort::AllocatorWithDefaultOptions alloc;
    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    for (size_t start = 0; start + W <= N; start += S) {
        for (int i = 0; i < W; i++)
            input_buf[i] = (value(start + i) - mean) / stddev;

        Ort::Value in_tensor = Ort::Value::CreateTensor<float>(
            mem_info, input_buf.data(), input_buf.size(), shape.data(), shape.size());
        const char* input_name = "input";
        const char* output_name = "output";

        try {
            auto out = session_->Run(Ort::RunOptions{nullptr},
                                     &input_name, &in_tensor, 1,
                                     &output_name, 1);
            float* data = out[0].GetTensorMutableData<float>();
            for (int i = 0; i < W; i++) {
                preds[start + i] += 1.0f / (1.0f + expf(-data[i]));
                counts[start + i] += 1.0f;
            }
        } catch (const Ort::Exception& e) {
            fprintf(stderr, "Inference failed at window %zu: %s\n", start / S, e.what());
            break;
        }
    }

    for (size_t i = 0; i < N; i++)
        if (counts[i] > 0) preds[i] /= counts[i];
    return preds;
}

// ----------------------------------------------------------------------------
// 后处理: 开操作(腐蚀+膨胀)去噪, 闭操作(膨胀+腐蚀)填缝
// ----------------------------------------------------------------------------
void Onet1dInfer::applyPostProcess(std::vector<int>& labels, int r_erode, int r_dilate) {
    const size_t N = labels.size();
    auto erode = [&](int r) {
        if (r <= 0) return;
        std::vector<int> tmp(N);
        for (size_t i = 0; i < N; i++) {
            size_t lo = (i >= (size_t)r) ? i - r : 0;
            size_t hi = std::min(i + r, N - 1);
            int v = 1;
            for (size_t j = lo; j <= hi; j++)
                if (labels[j] == 0) { v = 0; break; }
            tmp[i] = v;
        }
        labels.swap(tmp);
    };
    auto dilate = [&](int r) {
        if (r <= 0) return;
        std::vector<int> tmp(N);
        for (size_t i = 0; i < N; i++) {
            size_t lo = (i >= (size_t)r) ? i - r : 0;
            size_t hi = std::min(i + r, N - 1);
            int v = 0;
            for (size_t j = lo; j <= hi; j++)
                if (labels[j] == 1) { v = 1; break; }
            tmp[i] = v;
        }
        labels.swap(tmp);
    };
    // open: 擦除孤立噪声
    erode(r_erode);  dilate(r_erode);
    // close: 填补小间隙
    dilate(r_dilate); erode(r_dilate);
}

// ----------------------------------------------------------------------------
// 主推理流程
// ----------------------------------------------------------------------------
bool Onet1dInfer::run(const char* data_path, const Config& cfg, Result& result) {
    if (!session_) {
        fprintf(stderr, "Model not loaded. Call loadModel() first.\n");
        return false;
    }

    std::vector<Sample> samples;
    if (!parseDataFile(data_path, samples)) return false;
    const size_t N = samples.size();
    printf("Loaded %zu points\n", N);

    // 计算每个通道的均值/标准差 (Z-score)
    double sx = 0, sy = 0;
    for (auto& s : samples) { sx += s.left_x; sy += s.left_y; }
    float mean_x = (float)(sx / N), mean_y = (float)(sy / N);
    double vx = 0, vy = 0;
    for (auto& s : samples) {
        vx += (s.left_x - mean_x) * (s.left_x - mean_x);
        vy += (s.left_y - mean_y) * (s.left_y - mean_y);
    }
    float std_x = sqrtf((float)(vx / N)) + 1e-8f;
    float std_y = sqrtf((float)(vy / N)) + 1e-8f;

    // 独立推理 Left_X 和 Left_Y
    auto prob_x = inferChannel(samples, 0, mean_x, std_x);
    auto prob_y = inferChannel(samples, 1, mean_y, std_y);

    // 填充结果
    result.samples = std::move(samples);
    result.prob_x = std::move(prob_x);
    result.prob_y = std::move(prob_y);
    result.label_x.resize(N);
    result.label_y.resize(N);
    for (size_t i = 0; i < N; i++) {
        result.label_x[i] = result.prob_x[i] > cfg.threshold ? 1 : 0;
        result.label_y[i] = result.prob_y[i] > cfg.threshold ? 1 : 0;
    }

    // 后处理 (可选)
    if (cfg.max_gap > 0) {
        int before_x = 0, before_y = 0;
        for (size_t i = 0; i < N; i++) { before_x += result.label_x[i]; before_y += result.label_y[i]; }

        applyPostProcess(result.label_x, 2, cfg.max_gap);
        applyPostProcess(result.label_y, 2, cfg.max_gap);

        int after_x = 0, after_y = 0;
        for (size_t i = 0; i < N; i++) { after_x += result.label_x[i]; after_y += result.label_y[i]; }
        printf("Post-process open(r=2)+close(r=%d):\n", cfg.max_gap);
        printf("  Left_X: %d -> %d (delta=%+d)\n", before_x, after_x, after_x - before_x);
        printf("  Left_Y: %d -> %d (delta=%+d)\n", before_y, after_y, after_y - before_y);
    }
    return true;
}

// ----------------------------------------------------------------------------
// 保存 CSV
// ----------------------------------------------------------------------------
bool Onet1dInfer::saveCsv(const Result& result, const char* out_path) {
    FILE* f = fopen(out_path, "w");
    if (!f) {
        fprintf(stderr, "Cannot write output: %s\n", out_path);
        return false;
    }
    fprintf(f, "time,Left_X,Left_Y,prediction_X,label_X,prediction_Y,label_Y\n");
    for (size_t i = 0; i < result.size(); i++) {
        fprintf(f, "%.4f,%.4f,%.4f,%.4f,%d,%.4f,%d\n",
                result.samples[i].time,
                result.samples[i].left_x,
                result.samples[i].left_y,
                result.prob_x[i], result.label_x[i],
                result.prob_y[i], result.label_y[i]);
    }
    fclose(f);
    return true;
}

// ============================================================================
// 主程序
// ============================================================================
int main(int argc, char* argv[]) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <model.onnx> <data.txt> [threshold] [max_gap]\n", argv[0]);
        fprintf(stderr, "  threshold  分类阈值, 默认 0.5\n");
        fprintf(stderr, "  max_gap    闭操作半径(填缝), 默认 5, 0=禁用后处理\n");
        return 1;
    }

    Onet1dInfer::Config cfg;
    if (argc >= 4) cfg.threshold = (float)atof(argv[3]);
    if (argc >= 5) cfg.max_gap = atoi(argv[4]);

    Onet1dInfer infer;
    if (!infer.loadModel(argv[1])) return 1;

    Onet1dInfer::Result result;
    if (!infer.run(argv[2], cfg, result)) return 1;

    std::string csv_path = std::string(argv[2]) + ".predictions.csv";
    if (!infer.saveCsv(result, csv_path.c_str())) return 1;

    int pos_x = 0, pos_y = 0;
    for (size_t i = 0; i < result.size(); i++) { pos_x += result.label_x[i]; pos_y += result.label_y[i]; }

    printf("\nResults:\n");
    printf("  Total:        %zu\n", result.size());
    printf("  Left_X pos:   %d (%.2f%%)\n", pos_x, 100.0f * pos_x / result.size());
    printf("  Left_Y pos:   %d (%.2f%%)\n", pos_y, 100.0f * pos_y / result.size());
    printf("  Output CSV:   %s\n", csv_path.c_str());
    return 0;
}
