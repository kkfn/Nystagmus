// yolo26_infer.cpp - 眼动波形异常检测 · 模型推理库 实现
// 依赖: onnxruntime_cxx_api.h / onnxruntime_ep_c_api.h (仅编译本文件需要)
//      运行期需要 onnxruntime.dll 与 model.onnx

#include "yolo26_infer.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string>
#include <fstream>
#include <sstream>
#include <cstring>
#include <algorithm>
#include <limits>

// 手动初始化 ONNX Runtime C++ API，允许从 DLL 动态加载(无需链接 import lib)
#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"

// ---------------------------------------------------------------------------
namespace {
const int IMG_W = 512;
const int IMG_H = 128;
const int WINDOW_ORIG = 1024;                  // 每窗口原始采样点数
const int SAMPLE_STEP = 2;                     // 下采样倍数
const int WINDOW = WINDOW_ORIG / SAMPLE_STEP;  // 512 像素
const int PAD_TOP = 10;
const int PAD_BOTTOM = 10;
const int DRAW_TOP = PAD_TOP + 1;                     // 11
const int DRAW_H = IMG_H - PAD_TOP - PAD_BOTTOM - 2;  // 106, 留1px给线宽
const int DISC_R = 1;
const int RGB_BLUE[3] = {0, 0, 255};  // 单通道波形, X/Y 不区分
}  // namespace

// 数值范围: 窗口内真值 min/max (跳过 NaN), 保证完整绘制不削峰; 返回是否恒定
static bool robustRange(const std::vector<float>& v, size_t w0, int W,
                        float& p_low, float& p_high) {
    p_low = std::numeric_limits<float>::max();
    p_high = -std::numeric_limits<float>::max();
    for (int i = 0; i < W; i++) {
        float x = v[w0 + i];
        if (std::isnan(x)) continue;
        if (x < p_low) p_low = x;
        if (x > p_high) p_high = x;
    }
    if (p_low > p_high) { p_low = 0.0f; p_high = 1.0f; return true; }  // 全 NaN
    return p_high == p_low;                                           // 恒定
}

// round-half-to-even, 与 Python int(round(x)) 一致
static int roundHalfEven(double v) {
    double f = std::floor(v);
    double d = v - f;
    int r = (int)f;
    if (d > 0.5) return (int)std::ceil(v);
    if (d < 0.5) return r;
    return (r % 2 == 0) ? r : r + 1;
}

// 渲染 512x128 单行波形 (无抗锯齿 3px 圆点沿折线打点)
static void drawWave(std::vector<unsigned char>& img, const std::vector<float>& wave,
                     const int color[3]) {
    auto clamp_row = [&](int y) { return y < 0 ? 0 : (y > DRAW_H - 1 ? DRAW_H - 1 : y); };
    for (int i = 0; i < WINDOW - 1; i++) {
        float v0 = wave[i], v1 = wave[i + 1];
        if (std::isnan(v0) || std::isnan(v1)) continue;
        int x0 = i;
        int y0 = DRAW_TOP + clamp_row((int)std::floor(v0 * (DRAW_H - 1) + 0.5f));
        int x1 = i + 1;
        int y1 = DRAW_TOP + clamp_row((int)std::floor(v1 * (DRAW_H - 1) + 0.5f));
        int steps = std::max(std::max(std::abs(x1 - x0), std::abs(y1 - y0)), 1);
        for (int t = 0; t <= steps; t++) {
            int xx = roundHalfEven(x0 + (x1 - x0) * (double)t / steps);
            int yy = roundHalfEven(y0 + (y1 - y0) * (double)t / steps);
            for (int dy = -DISC_R; dy <= DISC_R; dy++) {
                for (int dx = -DISC_R; dx <= DISC_R; dx++) {
                    if (dx * dx + dy * dy > DISC_R * DISC_R) continue;
                    int px = xx + dx, py = yy + dy;
                    if (px < 0 || px >= IMG_W || py < 0 || py >= IMG_H) continue;
                    unsigned char* p = &img[(py * IMG_W + px) * 3];
                    p[0] = (unsigned char)color[0];
                    p[1] = (unsigned char)color[1];
                    p[2] = (unsigned char)color[2];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// PImpl: 隐藏 ONNX Runtime 等实现细节, 使头文件零第三方依赖
struct Yolo26Infer::Impl {
    void* ort_dll = nullptr;
    Ort::Env* env = nullptr;
    Ort::Session* session = nullptr;
    std::string input_name;
    std::string output_name;
    std::vector<Sample> samples;
    std::vector<int> mask_x;
    std::vector<int> mask_y;
};

const char* const Yolo26Infer::CLASS_NAME = "wave";

Yolo26Infer::Yolo26Infer() : impl_(new Impl()) {}

Yolo26Infer::~Yolo26Infer() {
    unload();
    delete impl_;
}

void Yolo26Infer::unload() {
    delete impl_->session;
    delete impl_->env;
    impl_->session = nullptr;
    impl_->env = nullptr;
    if (impl_->ort_dll) {
        FreeLibrary((HMODULE)impl_->ort_dll);
        impl_->ort_dll = nullptr;
    }
}

size_t Yolo26Infer::size() const { return impl_->samples.size(); }
const std::vector<int>& Yolo26Infer::maskX() const { return impl_->mask_x; }
const std::vector<int>& Yolo26Infer::maskY() const { return impl_->mask_y; }

bool Yolo26Infer::loadModel(const char* model_path) {
    char ort_path[MAX_PATH];
    GetModuleFileNameA(nullptr, ort_path, MAX_PATH);
    char* last_slash = strrchr(ort_path, '\\');
    if (last_slash) *(last_slash + 1) = '\0';
    strcat_s(ort_path, MAX_PATH, "onnxruntime.dll");

    impl_->ort_dll = LoadLibraryA(ort_path);
    if (!impl_->ort_dll) {
        fprintf(stderr, "Cannot load onnxruntime.dll (expected at: %s)\n", ort_path);
        return false;
    }
    auto fnGetApiBase =
        (const OrtApiBase* (*)(void))GetProcAddress((HMODULE)impl_->ort_dll, "OrtGetApiBase");
    if (!fnGetApiBase) {
        fprintf(stderr, "OrtGetApiBase not found\n");
        unload();
        return false;
    }
    const OrtApiBase* api_base = fnGetApiBase();
    Ort::InitApi(api_base->GetApi(ORT_API_VERSION));
    printf("ONNX Runtime loaded, API version: %d\n", ORT_API_VERSION);

    try {
        impl_->env = new Ort::Env(ORT_LOGGING_LEVEL_WARNING, "eyetrack");
        std::ifstream mf(model_path, std::ios::binary);
        if (!mf) {
            fprintf(stderr, "Cannot open model: %s\n", model_path);
            unload();
            return false;
        }
        mf.seekg(0, std::ios::end);
        size_t sz = (size_t)mf.tellg();
        mf.seekg(0);
        std::vector<char> buf(sz);
        mf.read(buf.data(), (std::streamsize)sz);
        impl_->session =
            new Ort::Session(*impl_->env, buf.data(), sz, Ort::SessionOptions{nullptr});

        Ort::AllocatorWithDefaultOptions alloc;
        auto in_name = impl_->session->GetInputNameAllocated(0, alloc);
        auto out_name = impl_->session->GetOutputNameAllocated(0, alloc);
        impl_->input_name = in_name.get();
        impl_->output_name = out_name.get();
    } catch (const Ort::Exception& e) {
        fprintf(stderr, "Session creation failed: %s\n", e.what());
        unload();
        return false;
    }
    printf("Model loaded: %s (input=%s output=%s)\n", model_path,
           impl_->input_name.c_str(), impl_->output_name.c_str());
    return true;
}

bool Yolo26Infer::parseDataFile(const char* path) {
    impl_->samples.clear();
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
        s.time = (float)atof(cols[0].c_str());
        s.left_x = (float)atof(cols[1].c_str());
        s.left_y = (float)atof(cols[2].c_str());
        impl_->samples.push_back(s);
    }
    if (impl_->samples.empty()) {
        fprintf(stderr, "No data found in: %s\n", path);
        return false;
    }
    printf("Loaded %zu points\n", impl_->samples.size());
    return true;
}

// ★ 核心推理函数: 1024 点波形 -> 检测段 (start-end, class=wave)
std::vector<Yolo26Infer::Detection> Yolo26Infer::detectWindow(
    const std::vector<float>& window, float threshold) {
    std::vector<Detection> dets;
    if (!impl_->session || (int)window.size() < WINDOW_ORIG) return dets;

    // 1) 下采样 1024 -> 512 (隔点取第 1 个), 统计 NaN
    std::vector<float> wave(WINDOW);
    int nan_cnt = 0;
    for (int i = 0; i < WINDOW; i++) {
        wave[i] = window[i * SAMPLE_STEP];
        nan_cnt += std::isnan(wave[i]) ? 1 : 0;
    }
    if (nan_cnt > WINDOW / 2) return dets;

    // 2) 在下采样后的 512 点上取 min/max 归一化到 [0,1] (与训练渲染一致)
    float p_low, p_high;
    bool is_const = robustRange(wave, 0, WINDOW, p_low, p_high);
    float denom = p_high - p_low;
    if (denom == 0.0f) denom = 1.0f;
    for (int i = 0; i < WINDOW; i++) {
        float val = wave[i];
        if (std::isnan(val)) { wave[i] = NAN; continue; }
        float n = is_const ? 0.5f : (val - p_low) / denom;
        if (n < 0.0f) n = 0.0f;
        if (n > 1.0f) n = 1.0f;
        wave[i] = n;
    }

    // 3) 渲染 512x128 单行波形
    std::vector<unsigned char> rgb((size_t)IMG_H * IMG_W * 3, 255);
    drawWave(rgb, wave, RGB_BLUE);

    // 4) 预处理为 NCHW float RGB /255
    std::vector<float> input_buf((size_t)3 * IMG_H * IMG_W);
    for (int h = 0; h < IMG_H; h++)
        for (int w = 0; w < IMG_W; w++) {
            int o = (h * IMG_W + w) * 3;
            input_buf[0 * IMG_H * IMG_W + h * IMG_W + w] = rgb[o + 0] / 255.0f;  // R
            input_buf[1 * IMG_H * IMG_W + h * IMG_W + w] = rgb[o + 1] / 255.0f;  // G
            input_buf[2 * IMG_H * IMG_W + h * IMG_W + w] = rgb[o + 2] / 255.0f;  // B
        }

    // 5) ONNX 推理 (end2end, 输出 [1,300,6]: x1,y1,x2,y2,conf,cls)
    std::vector<int64_t> in_shape = {1, 3, IMG_H, IMG_W};
    Ort::MemoryInfo mem_info =
        Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const char* in_name = impl_->input_name.c_str();
    const char* out_name = impl_->output_name.c_str();
    try {
        Ort::Value in_tensor = Ort::Value::CreateTensor<float>(
            mem_info, input_buf.data(), input_buf.size(), in_shape.data(), in_shape.size());
        auto out = impl_->session->Run(Ort::RunOptions{nullptr}, &in_name, &in_tensor, 1,
                                       &out_name, 1);
        const float* det = out[0].GetTensorData<float>();
        int64_t n_det = 1;
        auto shape = out[0].GetTensorTypeAndShapeInfo().GetShape();
        for (size_t i = 0; i < shape.size(); i++) n_det *= shape[i];
        int rows = (int)(n_det / 6);

        // 6) 解码: 每个检测框 -> 窗口内采样点区间
        for (int r = 0; r < rows; r++) {
            const float* d = det + r * 6;
            float conf = d[4];
            if (conf < threshold) continue;
            int sx0 = (int)std::lround(d[0]);
            int sx1 = (int)std::lround(d[2]);
            if (sx1 < sx0) std::swap(sx0, sx1);
            sx0 = std::max(0, sx0);
            sx1 = std::min(WINDOW - 1, sx1);
            Detection dt;
            dt.start = sx0 * SAMPLE_STEP;  // 像素 -> 采样点
            dt.end = std::min(WINDOW_ORIG - 1, (sx1 + 1) * SAMPLE_STEP - 1);
            dt.class_id = 0;  // "wave"
            dt.conf = conf;
            dets.push_back(dt);
        }
    } catch (const Ort::Exception& e) {
        fprintf(stderr, "Inference failed: %s\n", e.what());
    }
    return dets;
}

bool Yolo26Infer::run(const char* data_path, const Config& cfg) {
    if (!impl_->session) {
        fprintf(stderr, "Model not loaded. Call loadModel() first.\n");
        return false;
    }
    if (!parseDataFile(data_path)) return false;
    const size_t N = impl_->samples.size();
    impl_->mask_x.assign(N, 0);
    impl_->mask_y.assign(N, 0);
    if (N < WINDOW_ORIG) return true;

    std::vector<float> vx(N), vy(N);
    for (size_t i = 0; i < N; i++) {
        vx[i] = impl_->samples[i].left_x;
        vy[i] = impl_->samples[i].left_y;
    }

    size_t total_windows = 0;
    // 滑窗 -> 调用 detectWindow -> 窗口内 (start,end) 映射回全局采样点
    auto process_channel = [&](const std::vector<float>& v, std::vector<int>& mask) {
        std::vector<float> win(WINDOW_ORIG);
        for (size_t start = 0; start + WINDOW_ORIG <= N; start += (size_t)cfg.stride) {
            for (int i = 0; i < WINDOW_ORIG; i++) win[i] = v[start + i];
            std::vector<Detection> dets = detectWindow(win, cfg.threshold);
            for (const Detection& d : dets)
                for (int s = d.start; s <= d.end; s++)
                    if (start + s < N) mask[start + s] = 1;
            total_windows++;
        }
    };

    process_channel(vx, impl_->mask_x);
    process_channel(vy, impl_->mask_y);
    printf("Processed %zu windows per channel (stride=%d)\n", total_windows, cfg.stride);
    return true;
}

bool Yolo26Infer::saveCsv(const char* out_path) {
    FILE* f = fopen(out_path, "w");
    if (!f) {
        fprintf(stderr, "Cannot write: %s\n", out_path);
        return false;
    }
    fprintf(f, "time,Left_X,Left_Y,prediction_X,label_X,prediction_Y,label_Y\n");
    for (size_t i = 0; i < impl_->samples.size(); i++)
        fprintf(f, "%.4f,%.4f,%.4f,%d,0,%d,0\n", impl_->samples[i].time,
                impl_->samples[i].left_x, impl_->samples[i].left_y, impl_->mask_x[i],
                impl_->mask_y[i]);
    fclose(f);

    std::string seg_path = std::string(out_path) + ".segments.txt";
    FILE* g = fopen(seg_path.c_str(), "w");
    if (g) {
        fprintf(g, "channel,start_time,end_time\n");
        auto dump = [&](const char* ch, const std::vector<int>& mask) {
            size_t n = mask.size();
            size_t i = 0;
            while (i < n) {
                if (mask[i] == 1) {
                    size_t s = i;
                    while (i < n && mask[i] == 1) i++;
                    fprintf(g, "%s,%.4f,%.4f\n", ch, impl_->samples[s].time,
                            impl_->samples[i - 1].time);
                } else {
                    i++;
                }
            }
        };
        dump("X", impl_->mask_x);
        dump("Y", impl_->mask_y);
        fclose(g);
    }
    return true;
}
