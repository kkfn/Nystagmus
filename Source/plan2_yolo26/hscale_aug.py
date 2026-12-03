# -*- coding: utf-8 -*-
"""仅水平方向(时间轴)的缩放增广。

ultralytics 自带的 scale 是各向同性(同时缩放宽高)。本模块通过自定义 transform
+ 猴子补丁注入到 ultralytics 训练管线，实现只在水平方向随机缩放波形(模拟不同眼震周期)，
垂直方向保持不变。

用法(train.py 内):
    import hscale_aug
    hscale_aug.install(scale=0.25, p=0.5)
"""

import random

import cv2
import numpy as np

_PAD_VALUE = 114  # letterbox 灰底


class RandomHorizontalScale:
    """以概率 p 对图像做仅水平方向的随机缩放，输出尺寸不变。

    scale=0.25 表示缩放系数 f ~ U(0.75, 1.25)；f>1 时间拉伸(变慢)，f<1 时间压缩(变快)。
    """

    def __init__(self, scale=0.25, p=0.5):
        self.scale = scale
        self.p = p

    def __call__(self, labels):
        img = labels["img"]
        instances = labels.pop("instances")
        instances.convert_bbox(format="xywh")
        h, w = img.shape[:2]
        wn = 1 if instances.normalized else w

        if random.random() < self.p and len(instances) > 0:
            f = 1.0 + random.uniform(-self.scale, self.scale)
            new_w = max(2, int(round(w * f)))
            resized = cv2.resize(img, (new_w, h), interpolation=cv2.INTER_LINEAR)
            canvas = np.full((h, w, 3), _PAD_VALUE, dtype=img.dtype)
            if new_w >= w:
                x0 = (new_w - w) // 2
                canvas = np.ascontiguousarray(resized[:, x0 : x0 + w])
                offset = -x0
            else:
                x0 = (w - new_w) // 2
                canvas[:, x0 : x0 + new_w] = resized
                offset = x0
            img = canvas

            if instances.bboxes is not None and len(instances.bboxes):
                b = np.asarray(instances.bboxes, dtype=np.float32)
                cl = labels.get("cls")
                cl = None if cl is None else np.asarray(cl).reshape(-1)
                min_w = (1.0 / wn) if instances.normalized else 1.0
                new_boxes = []
                new_cls = []
                for i in range(len(b)):
                    cx = b[i, 0] * f + offset
                    bw = b[i, 2] * f
                    x1 = cx - bw / 2.0
                    x2 = cx + bw / 2.0
                    if x2 <= 0 or x1 >= w:
                        continue
                    x1c = max(0.0, min(float(w), x1))
                    x2c = max(0.0, min(float(w), x2))
                    nw = x2c - x1c
                    if nw <= min_w:
                        continue
                    new_boxes.append([(x1c + x2c) / 2.0, b[i, 1], nw, b[i, 3]])
                    if cl is not None:
                        new_cls.append(cl[i])
                nb = np.asarray(new_boxes, dtype=np.float32).reshape(-1, 4)
                instances.update(bboxes=nb)
                if cl is not None:
                    labels["cls"] = np.asarray(new_cls, dtype=cl.dtype).reshape(-1, 1)

        labels["img"] = np.ascontiguousarray(img)
        labels["instances"] = instances
        return labels


_state = {"scale": 0.25, "p": 0.5}


def install(scale=0.25, p=0.5):
    """把 RandomHorizontalScale 追加到 ultralytics 训练增广管线末尾。"""
    _state["scale"] = scale
    _state["p"] = p
    import ultralytics.data.dataset as ds

    if getattr(ds, "_hscale_installed", False):
        return
    _orig = ds.v8_transforms

    def _patched(dataset, imgsz, hyp, *args, **kwargs):
        compose = _orig(dataset, imgsz, hyp, *args, **kwargs)
        compose.transforms.append(
            RandomHorizontalScale(scale=_state["scale"], p=_state["p"])
        )
        return compose

    ds.v8_transforms = _patched
    ds._hscale_installed = True
