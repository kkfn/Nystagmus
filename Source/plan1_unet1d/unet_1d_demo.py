import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from unet import UNet

torch.set_flush_denormal(True)


def generate_1d_waveform(length=256, num_samples=100):
    """生成合成的1D波形数据"""
    X, y = [], []
    for _ in range(num_samples):
        t = np.linspace(0, 4 * np.pi, length)
        freq1 = np.random.uniform(0.5, 2.0)
        freq2 = np.random.uniform(2.0, 5.0)
        noise = np.random.randn(length) * 0.1

        signal = np.sin(freq1 * t) + 0.5 * np.sin(freq2 * t) + noise

        mask = np.zeros(length)
        mask[int(length * 0.3) : int(length * 0.7)] = 1

        X.append(signal)
        y.append(mask)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)

    X = (X - X.mean()) / (X.std() + 1e-8)

    return X, y


def main():
    length = 256
    num_samples = 200
    batch_size = 16
    epochs = 30
    learning_rate = 1e-3

    print("生成训练数据...")
    X_train, y_train = generate_1d_waveform(length, num_samples)
    X_test, y_test = generate_1d_waveform(length, num_samples // 5)

    X_train = torch.FloatTensor(X_train).unsqueeze(1)
    y_train = torch.FloatTensor(y_train).unsqueeze(1)
    X_test = torch.FloatTensor(X_test).unsqueeze(1)
    y_test = torch.FloatTensor(y_test).unsqueeze(1)

    print(f"训练数据形状: X={X_train.shape}, y={y_train.shape}")

    model = UNet(
        in_channels=1,
        out_classes=1,
        dimensions=1,
        num_encoding_blocks=4,
        out_channels_first_layer=32,
        normalization="batch",
        residual=False,
        padding=1,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    model = model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    train_dataset = torch.utils.data.TensorDataset(X_train, y_train)
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True
    )

    print("开始训练...")
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)

            optimizer.zero_grad()
            output = model(batch_x)
            loss = criterion(output, batch_y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        if (epoch + 1) % 5 == 0:
            print(f"Epoch [{epoch + 1}/{epochs}], Loss: {avg_loss:.4f}")

    print("训练完成!")

    model.eval()
    with torch.no_grad():
        X_test = X_test.to(device)
        predictions = torch.sigmoid(model(X_test)).cpu().numpy()

    test_loss = criterion(
        torch.FloatTensor(predictions).to(device), torch.FloatTensor(y_test).to(device)
    )
    print(f"测试集Loss: {test_loss:.4f}")

    idx = 0
    plt.figure(figsize=(12, 6))
    plt.subplot(2, 1, 1)
    plt.plot(X_test[idx, 0].cpu().numpy(), label="Input Signal")
    plt.plot(y_test[idx, 0].numpy(), label="Ground Truth", linestyle="--")
    plt.plot(predictions[idx, 0], label="Prediction", linestyle=":")
    plt.legend()
    plt.title("1D UNet Waveform Segmentation")
    plt.xlabel("Sample Point")
    plt.ylabel("Amplitude")

    plt.subplot(2, 1, 2)
    plt.plot(y_test[idx, 0].numpy(), label="Ground Truth", linestyle="--")
    plt.plot(predictions[idx, 0], label="Prediction", linestyle=":")
    plt.legend()
    plt.title("Segmentation Mask Comparison")
    plt.xlabel("Sample Point")
    plt.ylabel("Probability")

    plt.tight_layout()
    plt.savefig("unet_1d_result.png", dpi=150)
    print("结果已保存到 unet_1d_result.png")


if __name__ == "__main__":
    main()
