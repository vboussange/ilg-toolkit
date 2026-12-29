"""Multi-panel visualization helpers for conductance and cumulative current density maps."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def plot_conductance_and_current(
    centered_log_conductance: np.ndarray,
    current_density: np.ndarray,
    *,
    title: str = "",
    output_path: str | Path | None = None,
    vmin_log_c: float = -3.5,
    vmax_log_c: float = 3.5,
):
    """Plots a clean side-by-side figure of centered log-conductance and cumulative current density.

    Never draws individual population GPS coordinates.
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib.colors import LogNorm, Normalize
    except ImportError as exc:
        raise ImportError(
            "Plotting requires `matplotlib`: `pip install ilg-toolkit[viz]`."
        ) from exc

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8), facecolor="white")
    if title:
        fig.suptitle(title, fontsize=12.0, fontweight="bold", y=0.97)

    im0 = axes[0].imshow(
        centered_log_conductance,
        cmap="RdBu",
        norm=Normalize(vmin_log_c, vmax_log_c),
        interpolation="nearest",
    )
    axes[0].set_title("Centered Log-Conductance", fontsize=10.0, fontweight="bold")
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    cb0 = fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    cb0.set_label(r"$\eta - \bar{\eta}$")

    pos = current_density[current_density > 0]
    vmin_j = max(float(np.percentile(pos, 5)), 1e-3) if pos.size else 1e-3
    vmax_j = float(np.percentile(pos, 99.6)) if pos.size else 1.0
    if vmax_j <= vmin_j * 2.0:
        vmax_j = vmin_j * 10.0

    im1 = axes[1].imshow(
        current_density,
        cmap="inferno",
        norm=LogNorm(vmin=vmin_j, vmax=vmax_j),
        interpolation="nearest",
    )
    axes[1].set_title("Cumulative Current Density", fontsize=10.0, fontweight="bold")
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    cb1 = fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    cb1.set_label(r"$J_{\mathrm{cum}}$ [A/km] (log scale)")

    fig.tight_layout(rect=(0, 0, 1, 0.93 if title else 1.0))
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=220, facecolor="white")
    return fig
