import numpy as np
import onnxruntime as ort


# ---------- Merge logic (same as C++) ----------
def merge_close_segments(labels, wave, max_gap):
    if max_gap <= 0:
        return labels.copy()

    segs = []
    i = 0
    N = len(labels)
    while i < N:
        if labels[i] == 1:
            s = i
            while i < N and labels[i] == 1:
                i += 1
            segs.append((s, i - 1))
        else:
            i += 1
    if len(segs) < 2:
        return labels.copy()

    new_labels = np.zeros(N, dtype=np.int32)

    def avg_slope(start, end):
        if end <= start:
            return 0.0
        return (wave[end] - wave[start]) / (end - start)

    si = 0
    while si < len(segs):
        sj = si
        while sj + 1 < len(segs):
            gap_start = segs[sj][1] + 1
            gap_end = segs[sj + 1][0] - 1
            gap_len = gap_end - gap_start + 1
            if gap_len > max_gap or gap_len <= 0:
                break

            left_win = min(segs[sj][1] - segs[sj][0] + 1, 5)
            right_win = min(segs[sj + 1][1] - segs[sj + 1][0] + 1, 5)

            s_left = avg_slope(max(0, int(segs[sj][1]) - left_win), segs[sj][1])
            s_right = avg_slope(
                segs[sj + 1][0], min(N - 1, int(segs[sj + 1][0] + right_win))
            )
            s_gap = avg_slope(segs[sj][1], segs[sj + 1][0])

            if s_left * s_gap < 0 and abs(s_gap) > 0.1:
                break
            if s_right * s_gap < 0 and abs(s_gap) > 0.1:
                break
            sj += 1

        new_labels[segs[si][0] : segs[sj][1] + 1] = 1
        si = sj + 1

    return new_labels


def metrics(y_true, y_pred):
    TP = ((y_pred == 1) & (y_true == 1)).sum()
    TN = ((y_pred == 0) & (y_true == 0)).sum()
    FP = ((y_pred == 1) & (y_true == 0)).sum()
    FN = ((y_pred == 0) & (y_true == 1)).sum()
    acc = (TP + TN) / (TP + TN + FP + FN)
    prec = TP / (TP + FP) if TP + FP else 0
    rec = TP / (TP + FN) if TP + FN else 0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
    iou = TP / (TP + FP + FN) if TP + FP + FN else 0
    return acc, prec, rec, f1, iou


# ---------- Load validation data ----------
data = np.load("unet1d_data/val.npz")
val_x = data["x"]  # (N, 512, 1)
val_y = data["y"]  # (N, 512)

print(f"Val set: {val_x.shape[0]} windows")

# ---------- Inference ----------
sess = ort.InferenceSession("cpp_demo/model.onnx", providers=["CPUExecutionProvider"])
all_preds = []
for i in range(0, len(val_x), 32):
    batch = val_x[i : i + 32].transpose(0, 2, 1).astype(np.float32)  # (B, 1, 512)
    out = sess.run(None, {"input": batch})[0]  # (B, 1, 512)
    prob = 1.0 / (1.0 + np.exp(-out[:, 0, :]))
    all_preds.append(prob)
all_preds = np.concatenate(all_preds, axis=0)

# ---------- Evaluate at multiple thresholds and gap sizes ----------
for thresh in [0.5]:
    labels_before = (all_preds > thresh).astype(np.int32)
    m = metrics(val_y.ravel(), labels_before.ravel())
    print(f"\n{'=' * 60}")
    print(f"Threshold={thresh}")
    print(
        f"  BEFORE: Acc={m[0]:.4f} Prec={m[1]:.4f} Rec={m[2]:.4f} F1={m[3]:.4f} IoU={m[4]:.4f}"
    )

    best_f1 = m[3]
    best_gap = 0

    for max_gap in [5, 10, 15, 20, 25, 30, 40, 50]:
        labels_after = np.zeros_like(labels_before)
        for i in range(len(val_x)):
            labels_after[i] = merge_close_segments(
                labels_before[i], val_x[i, :, 0], max_gap
            )
        m2 = metrics(val_y.ravel(), labels_after.ravel())

        delta_f1 = m2[3] - m[3]
        marker = " <<<" if m2[3] > best_f1 else ""
        if m2[3] > best_f1:
            best_f1 = m2[3]
            best_gap = max_gap

        print(
            f"  gap={max_gap:3d}: Acc={m2[0]:.4f} Prec={m2[1]:.4f} "
            f"Rec={m2[2]:.4f} F1={m2[3]:.4f} IoU={m2[4]:.4f} "
            f"ΔF1={delta_f1:+.4f}{marker}"
        )

    print(f"\n  Best gap={best_gap}, F1: {m[3]:.4f} -> {best_f1:.4f}")
