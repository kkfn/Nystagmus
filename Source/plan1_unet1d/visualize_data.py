import numpy as np
import matplotlib.pyplot as plt
import os

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

DATA_DIR = "unet1d_data"
OUTPUT_DIR = "unet1d_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

train = np.load(os.path.join(DATA_DIR, "train.npz"))
val = np.load(os.path.join(DATA_DIR, "val.npz"))

train_x = train["x"]
train_y = train["y"]
val_x = val["x"]
val_y = val["y"]

print(f"Train X shape: {train_x.shape}  (samples, length, channels)")
print(f"Train Y shape: {train_y.shape}  (samples, length)")
print(f"Val   X shape: {val_x.shape}")
print(f"Val   Y shape: {val_y.shape}")
print(f"Train pos ratio: {train_y.mean():.4f}")
print(f"Val   pos ratio: {val_y.mean():.4f}")

train_pos = np.where(train_y.max(axis=1) == 1)[0].tolist()
train_neg = np.where(train_y.max(axis=1) == 0)[0].tolist()
val_pos = np.where(val_y.max(axis=1) == 1)[0].tolist()
val_neg = np.where(val_y.max(axis=1) == 0)[0].tolist()

print(f"Train: {len(train_pos)} pos, {len(train_neg)} neg")
print(f"Val:   {len(val_pos)} pos, {len(val_neg)} neg")

np.random.seed(42)
n = 4
samples = (
    list(range(min(n, len(train_pos))))[:2] + list(range(min(n, len(train_neg))))[:2]
)
train_idx = np.random.choice(train_pos, min(3, len(train_pos)), replace=False).tolist()
train_idx += np.random.choice(train_neg, min(3, len(train_neg)), replace=False).tolist()
val_idx = np.random.choice(val_pos, min(3, len(val_pos)), replace=False).tolist()
val_idx += np.random.choice(val_neg, min(3, len(val_neg)), replace=False).tolist()


def plot_samples(dataset, indices, title_prefix, save_name):
    fig, axes = plt.subplots(len(indices), 1, figsize=(14, 2.5 * len(indices)))
    if len(indices) == 1:
        axes = [axes]
    for i, idx in enumerate(indices):
        x = dataset[0][idx]  # (512, 1)
        y = dataset[1][idx]  # (512,)

        ax = axes[i]
        ax.plot(x[:, 0], label="Waveform", color="blue", alpha=0.7, linewidth=0.8)

        y_mask = y.astype(bool)
        ax2 = ax.twinx()
        ax2.fill_between(range(512), 0, y, alpha=0.2, color="green", label="Label")
        ax2.set_ylabel("Label (0/1)", color="green")
        ax2.set_ylim(-0.05, 1.15)

        ax.set_xlabel("Time Step (0-511)")
        ax.set_ylabel("Normalized Value")
        ax.set_title(f"{title_prefix} Sample {idx}  (pos_ratio={y.mean():.3f})")
        ax.legend(loc="upper left")
        ax.grid(True, alpha=0.3)
        ax2.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, save_name), dpi=150)
    plt.close()


plot_samples((train_x, train_y), train_idx, "Train", "data_preview_train.png")
plot_samples((val_x, val_y), val_idx, "Val", "data_preview_val.png")

fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(["Train"], [len(train_pos)], label="Positive")
ax.bar(["Train"], [len(train_neg)], bottom=[len(train_pos)], label="Negative")
ax.bar(["Val"], [len(val_pos)], label="Positive")
ax.bar(["Val"], [len(val_neg)], bottom=[len(val_pos)], label="Negative")
ax.set_ylabel("Count")
ax.set_title("Train / Val Split")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "data_distribution.png"), dpi=150)
plt.close()

print(f"\nPlots saved to {OUTPUT_DIR}/")
