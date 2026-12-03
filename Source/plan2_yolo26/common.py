# -*- coding: utf-8 -*-
"""公共工具：波形解析、渲染、标签转换。训练/推理/评估共用，保证图像一致。

单通道设计: 每张图只含一个通道的波形 (Left_X 或 Left_Y)，512x128，X/Y 不做区分，
统一用单类标签；检测框高=整幅图 (h=1.0)。

窗口设计: 每窗口取 WINDOW_ORIG=1024 个原始采样点，下采样 SAMPLE_STEP=2 倍到 512 像素，
时间跨度翻倍 -> 长周期波形在单图里可见更多周期, 提升信息密度。
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd

IMG_W, IMG_H = 512, 128
WINDOW_ORIG = 1024  # 每窗口的原始采样点数
SAMPLE_STEP = 2  # 下采样倍数 (1024 -> 512)
WINDOW_SIZE = 512  # 下采样后的像素长度 (= WINDOW_ORIG // SAMPLE_STEP)
STRIDE = 512  # 原始采样点上的滑窗步长 (50% 重叠)
MIN_BOX_W = 2

PAD_TOP = 10
PAD_BOTTOM = 10

BOX_YC = 0.5
BOX_H = 1.0


def downsample(wave):
    """将 1024 点原始窗口下采样为 512 点 (隔点采样, NaN 保留)。"""
    return wave[::SAMPLE_STEP]


def parse_file(full_path):
    with open(full_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    header_idx = None
    for i, line in enumerate(lines):
        if line.startswith("time\t"):
            header_idx = i
            break
    if header_idx is None:
        return None
    df = pd.read_csv(full_path, sep="\t", skiprows=header_idx, on_bad_lines="skip")
    if not {"time", "Left_X", "Left_Y"}.issubset(df.columns):
        return None
    time = pd.to_numeric(df["time"], errors="coerce").values
    left_x = pd.to_numeric(df["Left_X"], errors="coerce").values
    left_y = pd.to_numeric(df["Left_Y"], errors="coerce").values
    mask = ~np.isnan(time)
    return time[mask], left_x[mask], left_y[mask]


def norm_series(d):
    """窗口内 min/max 线性归一化到 [0,1] (填满可绘制区, 垂直居中)。"""
    lo, hi = np.nanmin(d), np.nanmax(d)
    if not np.isfinite(hi - lo) or hi - lo == 0:
        return np.full(len(d), 0.5)
    return np.clip((d - lo) / (hi - lo), 0.0, 1.0)


_BLUE = np.array([0, 0, 255], dtype=np.uint8)
_R = 1
_DISC = np.array(
    [
        (dy, dx)
        for dy in range(-_R, _R + 1)
        for dx in range(-_R, _R + 1)
        if dx * dx + dy * dy <= _R * _R
    ]
)


def _draw_wave(img, data, color):
    # 绘制中心区在 [PAD_TOP+1, IMG_H-PAD_BOTTOM-1]，留 1px 给线宽，保证 10px padding 纯净
    draw_top = PAD_TOP + 1
    draw_h = IMG_H - PAD_TOP - PAD_BOTTOM - 2
    for i in range(len(data) - 1):
        v0, v1 = data[i], data[i + 1]
        if not (np.isfinite(v0) and np.isfinite(v1)):
            continue
        y0 = draw_top + min(draw_h - 1, max(0, int(np.floor(v0 * (draw_h - 1) + 0.5))))
        y1 = draw_top + min(draw_h - 1, max(0, int(np.floor(v1 * (draw_h - 1) + 0.5))))
        x0, x1 = i, i + 1
        steps = max(abs(x1 - x0), abs(y1 - y0), 1)
        for t in range(steps + 1):
            xx = int(round(x0 + (x1 - x0) * t / steps))
            yy = int(round(y0 + (y1 - y0) * t / steps))
            ys = yy + _DISC[:, 0]
            xs = xx + _DISC[:, 1]
            valid = (ys >= 0) & (ys < img.shape[0]) & (xs >= 0) & (xs < img.shape[1])
            img[ys[valid], xs[valid]] = color


def render_wave_to_array(wave):
    """将单通道波形渲染为 (128, 512, 3) uint8 RGB 数组。

    与 C++ (cpp_demo/yolo26_infer.cpp) 使用同一栅格化算法:
    - 无抗锯齿, 3px 直径圆点沿折线打点
    - 蓝色波形, 白底
    """
    v = norm_series(wave)
    img = np.full((IMG_H, IMG_W, 3), 255, dtype=np.uint8)
    _draw_wave(img, v, _BLUE)
    return img


def render_wave_image(wave, path):
    from PIL import Image

    Image.fromarray(render_wave_to_array(wave)).save(path)


def filter_long_segments(time, segments, max_samples=128):
    """剔除时长超过 max_samples 个采样点的标注段（眼震一般不会持续很多秒）。"""
    out = []
    for s in segments:
        n = int(((time >= s["start"]) & (time <= s["end"])).sum())
        if n <= max_samples:
            out.append(s)
    return out


def window_boxes(time, w0, w1, segments):
    """把窗口内落在标注段内的原始采样区间映射为(下采样后)检测框。

    w0..w1 为原始采样索引 (窗口长 WINDOW_ORIG)。原始采样 idx 对应像素 idx // SAMPLE_STEP。
    """
    boxes = []
    tw = time[w0:w1]
    for s in segments:
        idx = np.where((tw >= s["start"]) & (tw <= s["end"]))[0]
        if len(idx) == 0:
            continue
        px0 = int(idx.min()) // SAMPLE_STEP
        px1 = int(idx.max()) // SAMPLE_STEP
        if px1 - px0 + 1 < MIN_BOX_W:
            continue
        xc = (px0 + px1) / 2.0 / IMG_W
        bw = (px1 - px0 + 1) / IMG_W
        boxes.append((0, xc, BOX_YC, bw, BOX_H))
    return boxes


def mask_to_segments(mask):
    segs = []
    i = 0
    n = len(mask)
    while i < n:
        if mask[i] > 0.5:
            s = i
            while i < n and mask[i] > 0.5:
                i += 1
            segs.append((int(s), int(i - 1)))
        else:
            i += 1
    return segs
