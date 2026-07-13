"""Fit compute-loss power laws to the scaling grid results and plot them.

Two fits:
  1. L(C) = E + A * C^(-alpha), C = 6 N D total training FLOPs — the
     "compute frontier" form; Kaplan/Chinchilla report alpha in the
     0.05-0.15 range for the frontier (expect noisier values at our scale).
  2. Chinchilla parametric form L(N, D) = E + A/N^alpha + B/D^beta,
     fit jointly across the grid.

    python -m scaling.fit_laws --results scaling/results.csv --out reports/figures
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit


def load_results(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["params"] = float(r["params"])
        r["tokens"] = float(r["tokens"])
        r["val_loss"] = float(r["val_loss"])
        r["compute"] = 6.0 * r["params"] * r["tokens"]
    return rows


def fit_compute_law(rows: list[dict]) -> tuple[float, float, float]:
    """L = E + A * C^(-alpha); returns (E, A, alpha)."""
    C = np.array([r["compute"] for r in rows])
    L = np.array([r["val_loss"] for r in rows])

    def f(c, E, logA, alpha):
        return E + np.exp(logA) * c ** (-alpha)

    p0 = (min(L) * 0.8, np.log(10.0), 0.1)
    popt, _ = curve_fit(f, C, L, p0=p0, maxfev=20000)
    E, logA, alpha = popt
    return E, float(np.exp(logA)), alpha


def fit_chinchilla(rows: list[dict]) -> tuple[float, float, float, float, float]:
    """L = E + A/N^alpha + B/D^beta; returns (E, A, alpha, B, beta)."""
    N = np.array([r["params"] for r in rows])
    D = np.array([r["tokens"] for r in rows])
    L = np.array([r["val_loss"] for r in rows])

    def f(nd, E, logA, alpha, logB, beta):
        n, d = nd
        return E + np.exp(logA) / n ** alpha + np.exp(logB) / d ** beta

    p0 = (min(L) * 0.8, np.log(400.0), 0.34, np.log(400.0), 0.28)  # Chinchilla's values
    popt, _ = curve_fit(f, (N, D), L, p0=p0, maxfev=50000)
    E, logA, alpha, logB, beta = popt
    return E, float(np.exp(logA)), alpha, float(np.exp(logB)), beta


def plot(rows: list[dict], compute_fit, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    E, A, alpha = compute_fit
    fig, ax = plt.subplots(figsize=(7, 5))
    for size in sorted({r["model"] for r in rows}):
        pts = [r for r in rows if r["model"] == size]
        ax.scatter([r["compute"] for r in pts], [r["val_loss"] for r in pts], label=size, s=40)
    cs = np.logspace(*np.log10([min(r["compute"] for r in rows),
                                max(r["compute"] for r in rows)]), 100)
    ax.plot(cs, E + A * cs ** (-alpha), "k--",
            label=f"fit: {E:.2f} + {A:.1f}·C^(-{alpha:.3f})")
    ax.set_xscale("log")
    ax.set_xlabel("training compute C = 6ND (FLOPs)")
    ax.set_ylabel("val loss (nats/token)")
    ax.legend()
    ax.set_title("Compute–loss scaling")
    fig.tight_layout()
    fig.savefig(out_dir / "scaling_law.png", dpi=160)
    print(f"plot -> {out_dir / 'scaling_law.png'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="scaling/results.csv")
    ap.add_argument("--out", default="reports/figures")
    args = ap.parse_args()

    rows = load_results(args.results)
    E, A, alpha = fit_compute_law(rows)
    print(f"compute law : L = {E:.3f} + {A:.2f} * C^(-{alpha:.4f})")
    if len(rows) >= 6:
        cE, cA, ca, cB, cb = fit_chinchilla(rows)
        print(f"chinchilla  : L = {cE:.3f} + {cA:.1f}/N^{ca:.3f} + {cB:.1f}/D^{cb:.3f}")
        print("  (Chinchilla paper: alpha=0.34, beta=0.28 — expect drift at small scale)")
    plot(rows, (E, A, alpha), Path(args.out))


if __name__ == "__main__":
    main()
