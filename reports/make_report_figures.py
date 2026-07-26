"""Generate report Images 2 (kernel speedup) and 4 (serving latency) from the
measured benchmark numbers. Image 3 (scaling_law.png) is produced by
scaling/fit_laws.py; Images 1 and 5 are hand-made (Excalidraw / ScreenToGif).

Numbers below were measured on a single RTX 5070 (12GB, bf16):
  * kernels : `python -m model.kernels.bench --rows 16384 --dim 768 --vocab 32768`
  * latency : `python -m inference.benchmarks.bench_latency --model 125m --rate R ...`
Re-run those and update the literals here to regenerate.

    python -m reports.make_report_figures
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("reports/figures")
OUT.mkdir(parents=True, exist_ok=True)

# --- Image 2: custom-kernel speedup (fwd+bwd, ms), eager vs fused Triton -------
KERNELS = ["RMSNorm\n(16384x768)", "CrossEntropy\n(16384x32768)"]
EAGER_MS = [3.026, 39.636]
FUSED_MS = [1.389, 11.694]
SPEEDUP = [e / f for e, f in zip(EAGER_MS, FUSED_MS)]


def kernel_bar() -> None:
    x = np.arange(len(KERNELS))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7, 5))
    b1 = ax.bar(x - w / 2, EAGER_MS, w, label="eager PyTorch", color="#9aa5b1")
    b2 = ax.bar(x + w / 2, FUSED_MS, w, label="fused Triton", color="#2f6fb0")
    ax.bar_label(b1, fmt="%.1f", padding=2, fontsize=9)
    ax.bar_label(b2, fmt="%.1f", padding=2, fontsize=9)
    for i, s in enumerate(SPEEDUP):
        ax.text(x[i], max(EAGER_MS[i], FUSED_MS[i]) * 1.08, f"{s:.2f}x faster",
                ha="center", fontsize=10, fontweight="bold", color="#1b4b72")
    ax.set_ylabel("fwd+bwd latency (ms, lower is better)")
    ax.set_xticks(x, KERNELS)
    ax.set_title("Custom Triton kernels vs eager PyTorch (RTX 5070, bf16)")
    ax.set_ylim(0, max(EAGER_MS) * 1.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "kernel_speedup.png", dpi=160)
    print(f"plot -> {OUT / 'kernel_speedup.png'}")


# --- Image 4: serving latency under open-loop Poisson load ---------------------
RATES = [1, 2, 4, 8]
TTFT_P50 = [97.2, 157.3, 342.7, 4841.6]
TTFT_P99 = [904.9, 1822.4, 2163.9, 38753.0]
ITL_P50 = [34.9, 57.0, 177.9, 233.1]
ITL_P99 = [117.4, 373.5, 396.4, 2144.0]


def latency_plot() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, p50, p99, title in (
        (ax1, TTFT_P50, TTFT_P99, "Time to first token (TTFT)"),
        (ax2, ITL_P50, ITL_P99, "Inter-token latency (ITL)"),
    ):
        ax.plot(RATES, p50, "o-", color="#2f6fb0", label="p50")
        ax.plot(RATES, p99, "s--", color="#c0504d", label="p99")
        ax.set_xlabel("request rate (req/s, Poisson)")
        ax.set_ylabel("latency (ms)")
        ax.set_yscale("log")
        ax.set_xticks(RATES)
        ax.set_title(title)
        ax.grid(True, which="both", ls=":", alpha=0.4)
        ax.legend()
    fig.suptitle("125M serving latency vs load — saturation knee past ~4 req/s (RTX 5070)")
    fig.tight_layout()
    fig.savefig(OUT / "latency.png", dpi=160)
    print(f"plot -> {OUT / 'latency.png'}")


# --- Image 3b: 125M pretraining loss curve -------------------------------------
# val loss logged every 200 steps during the 2400-step run; a few train-loss
# checkpoints read from logs/pretrain_125m.log.
VAL_STEPS = [200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400]
VAL_LOSS = [5.199, 4.397, 4.020, 3.834, 3.751, 3.628, 3.591, 3.533, 3.533, 3.462, 3.465, 3.458]
TRAIN_STEPS = [20, 400, 800, 1200, 1600, 2000, 2400]
TRAIN_LOSS = [8.60, 4.42, 3.83, 3.63, 3.53, 3.46, 3.39]


def loss_curve() -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(TRAIN_STEPS, TRAIN_LOSS, "o-", color="#9aa5b1", label="train")
    ax.plot(VAL_STEPS, VAL_LOSS, "s-", color="#2f6fb0", label="val")
    ax.set_xlabel("step")
    ax.set_ylabel("loss (nats/token)")
    ax.set_title("125M pretraining loss — FineWeb-Edu, 1.26B tokens (RTX 5070)")
    ax.grid(True, ls=":", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "loss_curve.png", dpi=160)
    print(f"plot -> {OUT / 'loss_curve.png'}")


if __name__ == "__main__":
    kernel_bar()
    latency_plot()
    loss_curve()
