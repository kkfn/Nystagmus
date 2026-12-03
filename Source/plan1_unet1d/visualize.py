import numpy as np
import matplotlib.pyplot as plt
import torch
import os

from unet1d import UNet1D

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

DATA_DIR = "unet1d_data"
MODEL_PATH = "unet1d_output/best_model.pth"
OUTPUT_DIR = "unet1d_output"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

val_data = np.load(os.path.join(DATA_DIR, "val.npz"))
val_x_all = torch.from_numpy(val_data["x"]).float().permute(0, 2, 1)
val_y_all = torch.from_numpy(val_data["y"]).float().unsqueeze(1)

model = UNet1D(in_channels=1, out_channels=1, base_filters=64).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

losses = np.load(os.path.join(OUTPUT_DIR, "losses.npz"), allow_pickle=True)
train_losses = losses["train_losses"]
val_losses = losses["val_losses"]

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(train_losses, label="Train Loss")
ax.plot(val_losses, label="Val Loss")
ax.set_xlabel("Epoch")
ax.set_ylabel("Loss")
ax.set_title("Training and Validation Loss")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "loss_curve.png"), dpi=150)
plt.close()

batch_size = 32
all_preds = []
all_trues = []
with torch.no_grad():
    for i in range(0, len(val_x_all), batch_size):
        batch_x = val_x_all[i : i + batch_size].to(DEVICE)
        batch_y = val_y_all[i : i + batch_size]
        preds = torch.sigmoid(model(batch_x)).cpu().squeeze(1)
        all_preds.append(preds)
        all_trues.append(batch_y.squeeze(1))

all_preds = torch.cat(all_preds, dim=0).numpy()
all_trues = torch.cat(all_trues, dim=0).numpy()

y_pred_bin = (all_preds > 0.5).astype(float)

TP = ((y_pred_bin == 1) & (all_trues == 1)).sum()
FP = ((y_pred_bin == 1) & (all_trues == 0)).sum()
FN = ((y_pred_bin == 0) & (all_trues == 1)).sum()
TN = ((y_pred_bin == 0) & (all_trues == 0)).sum()

accuracy = (TP + TN) / (TP + TN + FP + FN)
precision = TP / (TP + FP) if (TP + FP) > 0 else 0
recall = TP / (TP + FN) if (TP + FN) > 0 else 0
f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
iou = TP / (TP + FP + FN) if (TP + FP + FN) > 0 else 0

print(f"Validation Metrics (full val set):")
print(f"  Accuracy:  {accuracy:.4f}")
print(f"  Precision: {precision:.4f}")
print(f"  Recall:    {recall:.4f}")
print(f"  F1 Score:  {f1:.4f}")
print(f"  IoU:       {iou:.4f}")

num_samples = 6
indices = np.random.choice(
    len(val_x_all), min(num_samples, len(val_x_all)), replace=False
)

fig, axes = plt.subplots(num_samples, 2, figsize=(14, 3 * num_samples))

with torch.no_grad():
    for i, idx in enumerate(indices):
        x_inp = val_x_all[idx : idx + 1].to(DEVICE)
        y_true = val_y_all[idx].squeeze().numpy()
        y_pred = torch.sigmoid(model(x_inp)).cpu().squeeze().numpy()
        y_pred_bin_sample = (y_pred > 0.5).astype(float)

        ax1 = axes[i, 0]
        ax2 = axes[i, 1]

        ax1.plot(y_true, label="Ground Truth", color="green", alpha=0.7)
        ax1.plot(y_pred, label="Probability", color="blue", alpha=0.7)
        ax1.set_xlim(0, 511)
        ax1.set_ylim(-0.1, 1.1)
        ax1.set_title(f"Sample {idx} - Ground Truth vs Prediction")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2.plot(y_true, label="Ground Truth", color="green", alpha=0.7)
        ax2.plot(
            y_pred_bin_sample,
            label="Predicted (thr=0.5)",
            color="red",
            alpha=0.5,
            linestyle="--",
        )
        ax2.set_xlim(0, 511)
        ax2.set_ylim(-0.1, 1.1)
        ax2.set_title(f"Sample {idx} - Ground Truth vs Binary Prediction")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "predictions.png"), dpi=150)
plt.close()

print(f"\nPlots saved to {OUTPUT_DIR}/")
