from pathlib import Path

import torch
from torch import nn


class RegressionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.layers(x)


def main():
    torch.manual_seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    x = torch.linspace(-3, 3, 512).unsqueeze(1)
    y = (x + 1) ** 2
    indices = torch.randperm(len(x))
    train, test = indices[:400], indices[400:]
    x_train, y_train = x[train].to(device), y[train].to(device)
    x_test, y_test = x[test].to(device), y[test].to(device)

    model = RegressionModel().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)

    model.train()
    for epoch in range(1000):
        optimizer.zero_grad()
        prediction = model(x_train)
        loss = criterion(prediction, y_train)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 200 == 0:
            print(f"Epoch {epoch + 1}: loss={loss.item():.6f}")

    model.eval()
    with torch.inference_mode():
        expected = model(x_test)
        print(f"Test MSE: {criterion(expected, y_test).item():.6f}")

    checkpoint = Path(__file__).resolve().parents[1] / "checkpoints" / "regression.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint)

    restored = RegressionModel().to(device)
    restored.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    restored.eval()

    with torch.inference_mode():
        torch.testing.assert_close(restored(x_test), expected)
        samples = torch.tensor([[-2.0], [0.0], [2.0]], device=device)
        predictions = restored(samples)
        for value, prediction in zip(samples.cpu(), predictions.cpu()):
            print(f"x={value.item():.1f}, prediction={prediction.item():.4f}, actual={(value.item() + 1) ** 2:.4f}")

    print("Checkpoint verified:", checkpoint)


if __name__ == "__main__":
    main()
