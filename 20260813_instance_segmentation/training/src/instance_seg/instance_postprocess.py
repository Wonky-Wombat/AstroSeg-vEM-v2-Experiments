"""
Affinity -> instance label post-processing for the Phase-1 2D prototype.

Deliberately simple (classic ISBI-style boundary+watershed, no learned
agglomeration): the model's short-range affinities give a boundary map,
watershed floods that map from confident-interior seeds, restricted to the
predicted foreground. LSDs are only used as an auxiliary training signal in
this phase, not for agglomeration scoring.
"""

import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed


def watershed_from_affinities(affinity_probs, fg_mask, seed_threshold=0.9):
    """
    affinity_probs: (n_offsets, H, W) sigmoid affinity probabilities.
    fg_mask: (H, W) bool, predicted foreground (semantic class > 0).

    Seeds are the connected components of high-confidence "interior" pixels
    (mean affinity >= seed_threshold): two touching-but-distinct objects
    still yield separate seed components because their shared low-affinity
    boundary breaks connectivity at the threshold. Watershed then floods the
    boundary map from those seeds, restricted to fg_mask.

    Returns: (H, W) int32 instance label map (0 = background).
    """
    boundary = 1.0 - affinity_probs.mean(axis=0)  # high = likely object boundary
    boundary = np.where(fg_mask, boundary, 1.0)  # push background to "max boundary"

    interior_confidence = 1.0 - boundary
    seed_mask = (interior_confidence >= seed_threshold) & fg_mask

    if not np.any(seed_mask):
        # Nothing confident enough to seed from — fall back to treating the
        # whole foreground as one seed region per connected component.
        seed_mask = fg_mask

    markers, n_markers = ndi.label(seed_mask)
    if n_markers == 0:
        return np.zeros(fg_mask.shape, dtype=np.int32)

    labels = watershed(boundary, markers=markers, mask=fg_mask)
    return labels.astype(np.int32)
