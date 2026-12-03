import hashlib
import json
import os
import numpy as np
import pandas as pd

OUTPUT_DIR = "unet1d_data"
WINDOW_SIZE = 512
STRIDE = 256
VAL_SPLIT = 0.2
SEED = 42

SOURCES = [
    {"base": "../datav2", "annotation": "../datav2/.vngmark-selections.json"},
    {
        "base": "../data3/convert-05",
        "annotation": "../data3/convert-05/.vngmark-selections.json",
    },
    {
        "base": "../data3/convert-06",
        "annotation": "../data3/convert-06/.vngmark-selections.json",
    },
]

os.makedirs(OUTPUT_DIR, exist_ok=True)

all_windows = []
all_labels = []
all_splits = []


def file_split(rel_path):
    h = hashlib.sha1(rel_path.encode("utf-8")).hexdigest()
    return "val" if int(h[:2], 16) < int(VAL_SPLIT * 255) else "train"


def make_labels(time, segments):
    labels = np.zeros(len(time), dtype=np.float32)
    for seg in segments:
        mask = (time >= seg["start"]) & (time <= seg["end"])
        labels[mask] = 1.0
    return labels


def process_file(full_path, rel_path, segments_lx, segments_ly):
    global all_windows, all_labels, all_splits

    split = file_split(rel_path)

    with open(full_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    header_idx = None
    for i, line in enumerate(lines):
        if line.startswith("time\t"):
            header_idx = i
            break
    if header_idx is None:
        return 0

    df = pd.read_csv(full_path, sep="\t", skiprows=header_idx, on_bad_lines="skip")
    if "time" not in df.columns:
        return 0

    time = pd.to_numeric(df["time"], errors="coerce").values
    count = 0

    if "Left_X" in df.columns:
        left_x = pd.to_numeric(df["Left_X"], errors="coerce").values
        mask = ~(np.isnan(time) | np.isnan(left_x))
        t, wave = time[mask], left_x[mask]
        labels = make_labels(t, segments_lx.get(rel_path, []))
        wave_norm = (wave - np.mean(wave)) / (np.std(wave) + 1e-8)
        for start in range(0, len(t) - WINDOW_SIZE + 1, STRIDE):
            end = start + WINDOW_SIZE
            all_windows.append(wave_norm[start:end].reshape(WINDOW_SIZE, 1))
            all_labels.append(labels[start:end])
            all_splits.append(split)
            count += 1
        print(f"  {rel_path} Left_X: {len(t)} pts, {count} windows")

    if "Left_Y" in df.columns:
        left_y = pd.to_numeric(df["Left_Y"], errors="coerce").values
        mask = ~(np.isnan(time) | np.isnan(left_y))
        t, wave = time[mask], left_y[mask]
        labels = make_labels(t, segments_ly.get(rel_path, []))
        wave_norm = (wave - np.mean(wave)) / (np.std(wave) + 1e-8)
        c = 0
        for start in range(0, len(t) - WINDOW_SIZE + 1, STRIDE):
            end = start + WINDOW_SIZE
            all_windows.append(wave_norm[start:end].reshape(WINDOW_SIZE, 1))
            all_labels.append(labels[start:end])
            all_splits.append(split)
            c += 1
        print(f"  {rel_path} Left_Y: {len(t)} pts, {c} windows")
        count += c

    return count


total_windows = 0
for src in SOURCES:
    print(f"\n=== {src['annotation']} ===")
    with open(src["annotation"], "r", encoding="utf-8") as f:
        ann = json.load(f)

    marked = ann.get("markedFiles", [])
    segs_lx = ann.get("segmentsLeftX", {})
    segs_ly = ann.get("segmentsLeftY", {})

    for rel_path in marked:
        full_path = os.path.join(src["base"], rel_path)
        if not os.path.exists(full_path):
            print(f"  SKIP not found: {full_path}")
            continue
        total_windows += process_file(full_path, rel_path, segs_lx, segs_ly)

print(f"\n{'=' * 50}")
print(f"Total windows: {len(all_windows)}")
print(f"Positive label ratio: {np.mean([lbl.mean() for lbl in all_labels]):.4f}")

all_windows = np.array(all_windows, dtype=np.float32)
all_labels = np.array(all_labels, dtype=np.float32)
all_splits = np.array(all_splits)

train_idx = np.where(all_splits == "train")[0]
val_idx = np.where(all_splits == "val")[0]

train_x = all_windows[train_idx]
train_y = all_labels[train_idx]
val_x = all_windows[val_idx]
val_y = all_labels[val_idx]

np.savez_compressed(os.path.join(OUTPUT_DIR, "train.npz"), x=train_x, y=train_y)
np.savez_compressed(os.path.join(OUTPUT_DIR, "val.npz"), x=val_x, y=val_y)

print(f"Train: {train_x.shape[0]} windows, shape={train_x.shape[1:]}")
print(f"Val:   {val_x.shape[0]} windows, shape={val_x.shape[1:]}")
print(f"Train pos ratio: {train_y.mean():.4f}")
print(f"Val   pos ratio: {val_y.mean():.4f}")
