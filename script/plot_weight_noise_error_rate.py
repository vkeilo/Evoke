import json
import os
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
OUT = EXP_LOG / "mnist_cnn_weight_noise_error_rate.png"


def main() -> None:
    if not SRC.exists():
        raise FileNotFoundError(f"Missing source JSON: {SRC}")

    payload = json.loads(SRC.read_text(encoding="utf-8"))
    results = sorted(payload["results"], key=lambda item: item["noise_std"])

    x = np.array([item["noise_std"] for item in results], dtype=float)
    y = np.array([1.0 - item["test_accuracy"] for item in results], dtype=float)

    plt.figure(figsize=(8, 5))
    plt.plot(x, y, marker="o", linewidth=1.8, color="#2563eb")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Noise Strength (std, log scale)")
    plt.ylabel("Test Error Rate (log scale)")
    plt.title("MNIST CNN Weight Noise vs Test Error Rate (Log-Log)")
    plt.grid(True, which="both", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(OUT, dpi=200)
    plt.close()

    print(f"Saved plot to {OUT}")
    print(f"Points plotted: {len(results)}")
    print(f"Min noise: {x.min():.6e}")
    print(f"Max noise: {x.max():.6e}")


if __name__ == "__main__":
    main()
