import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP_LOG = ROOT / "exp_log"
EXP_LOG.mkdir(parents=True, exist_ok=True)
(EXP_LOG / ".mplconfig").mkdir(parents=True, exist_ok=True)
(EXP_LOG / ".cache").mkdir(parents=True, exist_ok=True)

os.environ["MPLCONFIGDIR"] = str((EXP_LOG / ".mplconfig").resolve())
os.environ["XDG_CACHE_HOME"] = str((EXP_LOG / ".cache").resolve())

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SRC = EXP_LOG / "mnist_cnn_weight_noise_robustness.json"
OUT = EXP_LOG / "mnist_cnn_weight_noise_robustness_no_max.png"


def main() -> None:
    if not SRC.exists():
        raise FileNotFoundError(f"Missing source JSON: {SRC}")

    payload = json.loads(SRC.read_text(encoding="utf-8"))
    results = payload["results"]
    max_noise = max(item["noise_std"] for item in results)
    filtered = [item for item in results if item["noise_std"] < max_noise]

    x = np.array([item["noise_std"] for item in filtered], dtype=float)
    y = np.array([item["test_accuracy"] for item in filtered], dtype=float)

    plt.figure(figsize=(8, 5))
    plt.plot(x, y, marker="o", linewidth=1.8, color="#ea580c")
    plt.xscale("log")
    plt.xlabel("Noise Strength (std)")
    plt.ylabel("Test Accuracy")
    plt.title("MNIST CNN Robustness Without Max Noise Point")
    plt.grid(True, which="both", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(OUT, dpi=200)
    plt.close()

    print(f"Saved plot to {OUT}")
    print(f"Removed noise level: {max_noise}")
    print(f"Kept points: {len(filtered)}")


if __name__ == "__main__":
    main()
