"""Shared qualitative comparison panel used by both the single-index CLI
(compare_interpolation.py) and the batch leave-one-out validation
(leaveoneout_stack_validation.py)."""
from pathlib import Path

import numpy as np


def save_panel(out_path: Path, panels: list[tuple[str, np.ndarray]], suptitle: str | None = None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4))
    if len(panels) == 1:
        axes = [axes]
    for ax, (title, arr) in zip(axes, panels):
        ax.imshow(arr, cmap="gray")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    if suptitle:
        fig.suptitle(suptitle, fontsize=11, y=1.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
