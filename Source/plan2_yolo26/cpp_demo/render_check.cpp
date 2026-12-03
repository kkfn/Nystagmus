// render_check.cpp - 渲染一致性测试: 将指定文件的第0个窗口渲染为 PPM
// 用法: render_check.exe data.txt out.ppm
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <limits>

const int IMG_W = 512, IMG_H = 128, DISC_R = 1;
const int WINDOW_ORIG = 1024, SAMPLE_STEP = 2;
const int WINDOW = WINDOW_ORIG / SAMPLE_STEP;
const int PAD_TOP = 10, PAD_BOTTOM = 10;
const int DRAW_TOP = PAD_TOP + 1;
const int DRAW_H = IMG_H - PAD_TOP - PAD_BOTTOM - 2;

struct S { float t, x, y; };

static bool parse(const char* path, std::vector<S>& v) {
    std::ifstream f(path);
    if (!f) return false;
    std::string line;
    bool header = false;
    while (std::getline(f, line)) {
        if (!header) {
            if (line.find("\tLeft_X") != std::string::npos) { header = true; continue; }
            continue;
        }
        std::stringstream ss(line);
        std::string tok; std::vector<std::string> c;
        while (std::getline(ss, tok, '\t')) c.push_back(tok);
        if (c.size() < 3) continue;
        v.push_back({(float)atof(c[0].c_str()), (float)atof(c[1].c_str()), (float)atof(c[2].c_str())});
    }
    return !v.empty();
}

static bool robustRange(const std::vector<float>& v, size_t w0, int W, float& p_low, float& p_high) {
    p_low = std::numeric_limits<float>::max();
    p_high = -std::numeric_limits<float>::max();
    for (int i = 0; i < W; i++) {
        float x = v[w0 + i];
        if (std::isnan(x)) continue;
        if (x < p_low) p_low = x;
        if (x > p_high) p_high = x;
    }
    if (p_low > p_high) { p_low = 0; p_high = 1; return true; }
    return p_high == p_low;
}

static int roundHalfEven(double v) {
    double f = std::floor(v), d = v - f;
    int r = (int)f;
    if (d > 0.5) return (int)std::ceil(v);
    if (d < 0.5) return r;
    return (r % 2 == 0) ? r : r + 1;
}

static void drawWave(std::vector<unsigned char>& img, const std::vector<float>& w, const int color[3]) {
    auto clamp_row = [&](int y) { return y < 0 ? 0 : (y > DRAW_H - 1 ? DRAW_H - 1 : y); };
    for (int i = 0; i < WINDOW - 1; i++) {
        float v0 = w[i], v1 = w[i + 1];
        if (std::isnan(v0) || std::isnan(v1)) continue;
        int x0 = i, y0 = DRAW_TOP + clamp_row((int)std::floor(v0 * (DRAW_H - 1) + 0.5f));
        int x1 = i + 1, y1 = DRAW_TOP + clamp_row((int)std::floor(v1 * (DRAW_H - 1) + 0.5f));
        int steps = std::max(std::max(std::abs(x1 - x0), std::abs(y1 - y0)), 1);
        for (int t = 0; t <= steps; t++) {
            int xx = roundHalfEven(x0 + (x1 - x0) * (double)t / steps);
            int yy = roundHalfEven(y0 + (y1 - y0) * (double)t / steps);
            for (int dy = -DISC_R; dy <= DISC_R; dy++)
                for (int dx = -DISC_R; dx <= DISC_R; dx++) {
                    if (dx * dx + dy * dy > DISC_R * DISC_R) continue;
                    int px = xx + dx, py = yy + dy;
                    if (px < 0 || px >= IMG_W || py < 0 || py >= IMG_H) continue;
                    unsigned char* p = &img[(py * IMG_W + px) * 3];
                    p[0] = (unsigned char)color[0]; p[1] = (unsigned char)color[1]; p[2] = (unsigned char)color[2];
                }
        }
    }
}

int main(int argc, char* argv[]) {
    if (argc < 3) { fprintf(stderr, "usage: render_check data.txt out.ppm\n"); return 1; }
    std::vector<S> samples;
    if (!parse(argv[1], samples)) { fprintf(stderr, "parse fail\n"); return 1; }
    std::vector<float> vx(samples.size());
    for (size_t i = 0; i < samples.size(); i++) vx[i] = samples[i].x;
    // 先下采样到 512 点, 再在其上取 min/max 归一化 (与 Python 训练渲染一致)
    std::vector<float> wx(WINDOW);
    for (int i = 0; i < WINDOW; i++) wx[i] = vx[i * SAMPLE_STEP];
    float p_low, p_high;
    bool is_const = robustRange(wx, 0, WINDOW, p_low, p_high);
    float denom = p_high - p_low;
    if (denom == 0) denom = 1;
    for (int i = 0; i < WINDOW; i++) {
        float a = wx[i];
        if (std::isnan(a)) { wx[i] = NAN; continue; }
        float n = is_const ? 0.5f : (a - p_low) / denom;
        if (n < 0) n = 0;
        if (n > 1) n = 1;
        wx[i] = n;
    }
    std::vector<unsigned char> rgb(IMG_H * IMG_W * 3, 255);
    const int blue[3] = {0, 0, 255};
    drawWave(rgb, wx, blue);
    FILE* f = fopen(argv[2], "wb");
    fprintf(f, "P6\n%d %d\n255\n", IMG_W, IMG_H);
    fwrite(rgb.data(), 1, rgb.size(), f);
    fclose(f);
    printf("wrote %s\n", argv[2]);
    return 0;
}
