import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from unet1d import UNet1D

DATA_DIR = "unet1d_data"
BATCH_SIZE = 16
EPOCHS = 200
LR = 1e-3
WARMUP_EPOCHS = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUTPUT_DIR = "unet1d_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

train_data = np.load(os.path.join(DATA_DIR, "train.npz"))
val_data = np.load(os.path.join(DATA_DIR, "val.npz"))

train_x = train_data["x"]
train_y = train_data["y"]
val_x = val_data["x"]
val_y = val_data["y"]

train_x = torch.from_numpy(train_x).float().permute(0, 2, 1)
train_y = torch.from_numpy(train_y).float().unsqueeze(1)
val_x = torch.from_numpy(val_x).float().permute(0, 2, 1)
val_y = torch.from_numpy(val_y).float().unsqueeze(1)

train_dataset = TensorDataset(train_x, train_y)
val_dataset = TensorDataset(val_x, val_y)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"Device: {DEVICE}")
print(f"Train: {len(train_dataset)} windows, Val: {len(val_dataset)} windows")


class FocalDiceLoss(nn.Module):
    def __init__(self, pos_weight, gamma=2.0, dice_weight=0.3):
        super().__init__()
        self.pos_weight = pos_weight
        self.gamma = gamma
        self.dice_weight = dice_weight

    def forward(self, logits, targets):
        # ---- Focal Loss ----
        p = torch.sigmoid(logits)
        ce = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, reduction="none", pos_weight=self.pos_weight
        )
        p_t = p * targets + (1 - p) * (1 - targets)
        focal_loss = ((1 - p_t) ** self.gamma * ce).mean()

        # ---- Dice Loss ----
        smooth = 1.0
        intersection = (p * targets).sum()
        dice = (2.0 * intersection + smooth) / (p.sum() + targets.sum() + smooth)
        dice_loss = 1.0 - dice

        return focal_loss + self.dice_weight * dice_loss


model = UNet1D(in_channels=1, out_channels=1, base_filters=64).to(DEVICE)
pos_weight = torch.tensor([(1 - train_y.mean()) / (train_y.mean() + 1e-8)]).to(DEVICE)
criterion = FocalDiceLoss(pos_weight=pos_weight, gamma=2.0, dice_weight=0.3)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.995)

train_losses = []
val_losses = []

best_val_acc = -1.0
for epoch in range(EPOCHS):
    # LR warmup
    if epoch < WARMUP_EPOCHS:
        lr = LR * (epoch + 1) / WARMUP_EPOCHS
        for pg in optimizer.param_groups:
            pg["lr"] = lr

    model.train()
    train_loss = 0.0
    for batch_x, batch_y in train_loader:
        batch_x = batch_x.to(DEVICE)
        batch_y = batch_y.to(DEVICE)

        # Label-invariant data augmentation
        batch_x = batch_x * torch.empty(batch_x.size(0), 1, 1, device=DEVICE).uniform_(
            0.8, 1.2
        )  # amplitude ±15%
        batch_x = batch_x + torch.empty(batch_x.size(0), 1, 1, device=DEVICE).uniform_(
            -0.05, 0.05
        )  # baseline
        batch_x = batch_x + torch.randn_like(batch_x) * 0.001  # noise

        optimizer.zero_grad()
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        train_loss += loss.item()

    train_loss /= len(train_loader)

    if epoch >= WARMUP_EPOCHS:
        scheduler.step()

    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for batch_x, batch_y in val_loader:
            batch_x = batch_x.to(DEVICE)
            batch_y = batch_y.to(DEVICE)
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            val_loss += loss.item()

            preds = (torch.sigmoid(outputs) > 0.5).float()
            val_correct += (preds == batch_y).sum().item()
            val_total += batch_y.numel()

    val_loss /= len(val_loader)
    val_acc = val_correct / val_total

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "best_model.pth"))
        print(f"-- Best model saved (acc={best_val_acc:.4f})")

    print(
        f"Epoch {epoch + 1:3d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_acc:.4f}"
    )

np.savez(
    os.path.join(OUTPUT_DIR, "losses.npz"),
    train_losses=np.array(train_losses),
    val_losses=np.array(val_losses),
)

print(
    f"\nTraining done. Best Val Acc: {best_val_acc:.4f} → {OUTPUT_DIR}/best_model.pth"
)
