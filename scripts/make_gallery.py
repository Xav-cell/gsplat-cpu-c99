#!/usr/bin/env python3
"""
Builds the 300-DPI gsplat_optimization_gallery.png from live C99 outputs:
  Row 1: Target vs Step 0 / Step 50 / Step 200 / Final (128x128 2D differentiable fitting)
  Row 2: PSNR (dB) + Adaptive Densification curve & L2/L1 Loss curve (log scale)
  Row 3: 3D EWA Gaussian Splatting Turntable Renders (2,400 3D Gaussians at 320x240)
"""

import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT_PNG = os.path.join(ROOT, "gsplat_optimization_gallery.png")


def load_ppm(name: str) -> np.ndarray:
    path = os.path.join(RES, name)
    return np.asarray(Image.open(path))


def load_history() -> dict[str, np.ndarray]:
    path = os.path.join(RES, "loss_history.csv")
    steps, l2, l1, psnr, ng = [], [], [], [], []
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            steps.append(int(r["step"]))
            l2.append(float(r["loss_l2"]))
            l1.append(float(r["loss_l1"]))
            psnr.append(float(r["psnr_db"]))
            ng.append(int(r["num_gaussians"]))
    return {
        "step": np.array(steps),
        "l2": np.array(l2),
        "l1": np.array(l1),
        "psnr": np.array(psnr),
        "ng": np.array(ng),
    }


def main() -> int:
    hist = load_history()
    final_step = int(hist["step"][-1])

    def stat_at(s: int) -> tuple[float, int]:
        idx = int(np.searchsorted(hist["step"], s))
        return float(hist["psnr"][idx]), int(hist["ng"][idx])

    p0, n0 = stat_at(0)
    p50, n50 = stat_at(50)
    p200, n200 = stat_at(200)
    pf, nf = stat_at(final_step)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
    })

    fig = plt.figure(figsize=(15.5, 11.8), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    outer = gridspec.GridSpec(3, 1, height_ratios=[1.05, 1.0, 1.15], hspace=0.34,
                              top=0.92, bottom=0.04, left=0.04, right=0.96)

    # Row 1: 5 optimization snapshots
    gs1 = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=outer[0], wspace=0.14)
    panels = [
        ("target.ppm", "Target Image (128×128)"),
        ("step_000.ppm", f"Step 0 (Init, N={n0})\nPSNR: {p0:.2f} dB"),
        ("step_050.ppm", f"Step 50 (N={n50})\nPSNR: {p50:.2f} dB"),
        ("step_200.ppm", f"Step 200 (N={n200})\nPSNR: {p200:.2f} dB"),
        ("step_final.ppm", f"Step {final_step} (Final, N={nf})\nPSNR: {pf:.2f} dB"),
    ]
    for i, (fn, title) in enumerate(panels):
        ax = fig.add_subplot(gs1[0, i])
        ax.imshow(load_ppm(fn), interpolation="nearest")
        ax.set_title(title, fontsize=9.8, fontweight="bold", color="#0F172A", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#10B981" if i == 4 else "#94A3B8")
            sp.set_linewidth(2.0 if i == 4 else 1.0)

    # Row 2: PSNR + Densification curve & L2/L1 Loss curve
    gs2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.22)

    ax_psnr = fig.add_subplot(gs2[0, 0])
    ax_psnr.set_facecolor("#F8FAFC")
    ax_psnr.grid(True, linestyle="--", linewidth=0.5, alpha=0.55, color="#94A3B8")
    ax_psnr.plot(hist["step"], hist["psnr"], color="#2563EB", linewidth=2.2, label="PSNR (dB)")
    ax_psnr.set_xlabel("Adam Optimization Step", fontsize=9.8, fontweight="bold")
    ax_psnr.set_ylabel("PSNR (dB)  →  Higher is Better", fontsize=9.8, fontweight="bold", color="#2563EB")
    ax_psnr.tick_params(axis="y", labelcolor="#2563EB")
    ax_psnr.set_title(f"PSNR Progression ({p0:.2f} dB → {pf:.2f} dB) & Adaptive Densification",
                      fontsize=10.8, fontweight="bold", pad=8)

    ax_ng = ax_psnr.twinx()
    ax_ng.step(hist["step"], hist["ng"], where="post", color="#10B981", linewidth=1.8,
               linestyle="--", label="Active Gaussians (N)")
    ax_ng.set_ylabel("Active 2D Gaussians (N)", fontsize=9.8, fontweight="bold", color="#059669")
    ax_ng.tick_params(axis="y", labelcolor="#059669")

    lines1, labels1 = ax_psnr.get_legend_handles_labels()
    lines2, labels2 = ax_ng.get_legend_handles_labels()
    ax_psnr.legend(lines1 + lines2, labels1 + labels2, loc="lower right",
                   fontsize=8.5, frameon=True, facecolor="white")

    ax_loss = fig.add_subplot(gs2[0, 1])
    ax_loss.set_facecolor("#F8FAFC")
    ax_loss.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.55, color="#94A3B8")
    ax_loss.semilogy(hist["step"], hist["l2"], color="#EF4444", linewidth=2.0, label="L2 (MSE) Loss")
    ax_loss.semilogy(hist["step"], hist["l1"], color="#F59E0B", linewidth=2.0, label="L1 (MAE) Loss")
    ax_loss.set_xlabel("Adam Optimization Step", fontsize=9.8, fontweight="bold")
    ax_loss.set_ylabel("Loss (log scale)", fontsize=9.8, fontweight="bold")
    ax_loss.set_title("Differentiable Rendering Loss Convergence (Analytical Backprop + Adam)",
                      fontsize=10.8, fontweight="bold", pad=8)
    ax_loss.legend(loc="upper right", fontsize=8.8, frameon=True, facecolor="white")

    # Row 3: 3D EWA Gaussian Splatting Multi-View Turntable Renders
    gs3 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[2], wspace=0.14)
    views = [
        ("view_0.ppm", "3D EWA Splatting — View 1 (Azimuth 20°, 2,400 Gaussians)"),
        ("view_1.ppm", "3D EWA Splatting — View 2 (Azimuth 135°, Elevated)"),
        ("view_2.ppm", "3D EWA Splatting — View 3 (Azimuth 255°, Low Angle)"),
    ]
    for i, (fn, title) in enumerate(views):
        ax = fig.add_subplot(gs3[0, i])
        ax.imshow(load_ppm(fn))
        ax.set_title(title, fontsize=9.8, fontweight="bold", color="#0F172A", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#475569")
            sp.set_linewidth(1.2)

    fig.suptitle(
        "gsplat-cpu-c99 — Differentiable 2D/3D Gaussian Splatting & Analytical Adam Optimizer (Zero-Dependency ISO C99)",
        fontsize=13.2,
        fontweight="bold",
        y=0.968,
    )
    plt.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"Saved 300-DPI gallery: {OUT_PNG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
