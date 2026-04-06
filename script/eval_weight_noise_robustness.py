import copy
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "exp_log" / ".mplconfig"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / "exp_log" / ".cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from script.run_mnist_cnn_experiment import DATA_DIR, LOG_DIR, MODEL_PATH, SEED, SimpleCNN, set_seed


RESULTS_PATH = LOG_DIR / "mnist_cnn_weight_noise_robustness.json"
PLOT_PATH = LOG_DIR / "mnist_cnn_weight_noise_robustness.png"
NOISE_LEVELS = np.logspace(-6, -1, num=20)
BATCH_SIZE = 512


def select_device() -> torch.device:
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_test_loader() -> DataLoader:
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )
    test_dataset = datasets.MNIST(
        root=str(DATA_DIR),
        train=False,
        download=False,
        transform=transform,
    )
    return DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )


class CheckpointCNN(nn.Module):
    def __init__(
        self,
        conv_channels: tuple[int, int, int, int],
        hidden_dims: tuple[int, int],
        conv_dropouts: tuple[float, float] = (0.1, 0.15),
        linear_dropouts: tuple[float, float] = (0.4, 0.3),
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = conv_channels
        h1, h2 = hidden_dims
        self.features = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(p=conv_dropouts[0]),
            nn.Conv2d(c2, c3, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c3, c4, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(p=conv_dropouts[1]),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c4 * 7 * 7, h1),
            nn.ReLU(inplace=True),
            nn.Dropout(p=linear_dropouts[0]),
            nn.Linear(h1, h2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=linear_dropouts[1]),
            nn.Linear(h2, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += loss.item() * images.size(0)
            predictions = logits.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def add_weight_noise(model: nn.Module, noise_std: float) -> None:
    with torch.no_grad():
        for name, param in model.named_parameters():
            if not param.dtype.is_floating_point:
                continue
            noise = torch.randn_like(param) * noise_std
            param.add_(noise)


def build_model_from_state_dict(state_dict: dict[str, torch.Tensor]) -> nn.Module:
    conv_channels = (
        int(state_dict["features.0.weight"].shape[0]),
        int(state_dict["features.2.weight"].shape[0]),
        int(state_dict["features.6.weight"].shape[0]),
        int(state_dict["features.8.weight"].shape[0]),
    )
    hidden_dims = (
        int(state_dict["classifier.1.weight"].shape[0]),
        int(state_dict["classifier.4.weight"].shape[0]),
    )
    model = CheckpointCNN(conv_channels=conv_channels, hidden_dims=hidden_dims)
    model.load_state_dict(state_dict)
    return model


def main() -> None:
    set_seed(SEED)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model weights not found: {MODEL_PATH}")

    device = select_device()
    print(f"Using device: {device}")
    print(f"Loading weights from: {MODEL_PATH}")

    state_dict = torch.load(MODEL_PATH, map_location="cpu")
    base_model = build_model_from_state_dict(state_dict)
    print(
        "Checkpoint architecture:",
        {
            "conv_channels": [
                int(state_dict["features.0.weight"].shape[0]),
                int(state_dict["features.2.weight"].shape[0]),
                int(state_dict["features.6.weight"].shape[0]),
                int(state_dict["features.8.weight"].shape[0]),
            ],
            "hidden_dims": [
                int(state_dict["classifier.1.weight"].shape[0]),
                int(state_dict["classifier.4.weight"].shape[0]),
            ],
        },
    )

    test_loader = build_test_loader()
    criterion = nn.CrossEntropyLoss()

    baseline_model = copy.deepcopy(base_model).to(device)
    baseline_loss, baseline_acc = evaluate(baseline_model, test_loader, criterion, device)
    print(f"Baseline - test_loss: {baseline_loss:.4f} - test_acc: {baseline_acc:.4f}")

    results = []
    for noise_std in NOISE_LEVELS:
        noisy_model = copy.deepcopy(base_model).to(device)
        add_weight_noise(noisy_model, float(noise_std))
        test_loss, test_acc = evaluate(noisy_model, test_loader, criterion, device)
        record = {
            "noise_std": float(noise_std),
            "test_loss": test_loss,
            "test_accuracy": test_acc,
        }
        results.append(record)
        print(
            f"Noise {noise_std:.6e} - "
            f"test_loss: {test_loss:.4f} - "
            f"test_acc: {test_acc:.4f}"
        )

    payload = {
        "model_path": str(MODEL_PATH.relative_to(ROOT)),
        "device": str(device),
        "noise_type": "additive_gaussian_on_weights",
        "noise_levels": [float(level) for level in NOISE_LEVELS],
        "baseline": {
            "test_loss": baseline_loss,
            "test_accuracy": baseline_acc,
        },
        "results": results,
    }
    RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    x = np.array([item["noise_std"] for item in results], dtype=float)
    accuracy = np.array([item["test_accuracy"] for item in results], dtype=float)
    error_rate_pct = (1.0 - accuracy) * 100.0

    plt.figure(figsize=(8, 5))
    plt.plot(x, error_rate_pct, marker="o", linewidth=1.8, color="#0f766e")
    plt.xscale("log")
    plt.yscale("log")
    plt.gca().invert_yaxis()
    plt.xlabel("Noise Strength (std)")
    plt.ylabel("Test Error Rate (%)")
    plt.title("MNIST CNN Weight Noise vs Test Error Rate")
    plt.grid(True, which="both", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=200)
    plt.close()

    print(f"Saved robustness results to {RESULTS_PATH}")
    print(f"Saved plot to {PLOT_PATH}")


if __name__ == "__main__":
    main()
