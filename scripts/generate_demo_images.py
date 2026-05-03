"""Generate the demo images embedded in the README.

Produces:
- docs/demo_synthetic.png  — clean | observed | reconstructed (3 panels)
- docs/demo_cells3d.png    — observed | reconstructed (2 panels)

Run after material changes to the algorithms or example configs:

    python scripts/generate_demo_images.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from deconv_pipe.stages import (
    degrade,
    gaussian_psf,
    load_cells3d_slice,
    richardson_lucy,
    synthetic_image,
)
from deconv_pipe.stages.metrics import compute_metrics

DOCS = Path(__file__).resolve().parent.parent / "docs"


def _show(ax: plt.Axes, image: np.ndarray, title: str) -> None:
    ax.imshow(image, cmap="gray", vmin=0.0, vmax=float(image.max()))
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def make_synthetic_demo(output_path: Path) -> None:
    """3-panel: clean | observed (blurred + noisy) | RL reconstruction."""
    clean = synthetic_image(size=256, n_blobs=30, blob_sigma=2.0, seed=1)
    psf = gaussian_psf(sigma=2.0, size=21)
    observed = degrade(clean=clean, psf=psf, poisson_scale=200.0, seed=1)
    reconstructed = np.asarray(
        richardson_lucy(jnp.asarray(observed), jnp.asarray(psf), iterations=30)
    )

    psnr_obs, _ = compute_metrics(reconstructed=observed, ground_truth=clean)
    psnr_rec, _ = compute_metrics(reconstructed=reconstructed, ground_truth=clean)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    _show(axes[0], clean, "Clean (ground truth)")
    _show(axes[1], observed, f"Observed — Poisson + Gaussian blur\nPSNR = {psnr_obs:.1f} dB")
    _show(
        axes[2],
        reconstructed,
        f"Reconstructed — Richardson-Lucy (JAX, 30 iter)\nPSNR = {psnr_rec:.1f} dB",
    )
    fig.suptitle("Synthetic evaluation: clean → forward model → deconvolved", fontsize=11)
    plt.tight_layout()
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def make_cells3d_demo(output_path: Path) -> None:
    """2-panel: cells3d observed slice | RL reconstruction."""
    observed = load_cells3d_slice(z_slice=30, channel=1)
    psf = gaussian_psf(sigma=2.0, size=31)
    reconstructed = np.asarray(
        richardson_lucy(jnp.asarray(observed), jnp.asarray(psf), iterations=30)
    )

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    _show(axes[0], observed, "Observed — skimage.data.cells3d (z=30, nuclei)")
    _show(axes[1], reconstructed, "Reconstructed — Richardson-Lucy (JAX, 30 iter)")
    fig.suptitle("Real-data run: fluorescence microscopy slice → deconvolved", fontsize=11)
    plt.tight_layout()
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    jax.config.update("jax_platform_name", "cpu")
    DOCS.mkdir(parents=True, exist_ok=True)

    synthetic_path = DOCS / "demo_synthetic.png"
    cells3d_path = DOCS / "demo_cells3d.png"

    make_synthetic_demo(synthetic_path)
    print(f"Wrote {synthetic_path}")
    make_cells3d_demo(cells3d_path)
    print(f"Wrote {cells3d_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
