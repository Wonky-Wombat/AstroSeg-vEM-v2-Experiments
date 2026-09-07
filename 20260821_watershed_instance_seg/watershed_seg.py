"""Distance-transform + marker-controlled watershed instance splitting.

Report §3.1 / §2's "P0, zero training cost" pick: classic image-processing
method, no network, works directly on an existing binary foreground mask.
Splits a blob wherever there's a "neck" (local narrowing) between two
roughly-convex regions -- known to work well for soma-like round shapes and
to under-perform on thin branching processes (flagged explicitly in the
roadmap artifact, this prototype exists to find out how much that actually
matters on this project's real masks).

Standard scikit-image recipe (scikit-image docs, "Watershed segmentation"
example): distance transform -> local maxima as one-marker-per-instance
seeds -> watershed floods the *inverted* distance field from those seeds,
constrained to stay inside the foreground mask.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed


def watershed_split(binary_mask: np.ndarray, min_distance: int = 10):
    """Split a binary foreground mask into instances.

    min_distance: minimum separation (px) between two accepted seed peaks.
    Smaller -> more, closer-together instances (over-segmentation risk);
    larger -> fewer, more confident instances (under-segmentation risk).
    This is the one knob that trades off the failure mode the roadmap
    artifact warned about.

    Returns (labels, distance): labels is an int32 instance map (0 =
    background), distance is the raw EDT (returned for visualization).
    """
    binary_mask = binary_mask.astype(bool)
    if not binary_mask.any():
        return np.zeros(binary_mask.shape, dtype=np.int32), np.zeros(binary_mask.shape, dtype=np.float64)

    distance = ndi.distance_transform_edt(binary_mask)
    coords = peak_local_max(distance, min_distance=min_distance, labels=binary_mask)
    seed_mask = np.zeros(distance.shape, dtype=bool)
    seed_mask[tuple(coords.T)] = True
    markers, _ = ndi.label(seed_mask)
    labels = watershed(-distance, markers=markers, mask=binary_mask)
    return labels.astype(np.int32), distance


def _self_test():
    """Two overlapping disks, no ground truth needed -- just confirms the
    algorithm actually separates a blob with a visible neck, and does NOT
    split a single convex blob it's given alone."""
    h, w = 200, 300
    yy, xx = np.mgrid[0:h, 0:w]

    def disk(cx, cy, r):
        return ((xx - cx) ** 2 + (yy - cy) ** 2) <= r ** 2

    two_touching = disk(90, 100, 55) | disk(210, 100, 55)  # centers 120px apart, radii 55 -> overlap, has a neck
    one_alone = disk(150, 100, 70)

    labels_two, _ = watershed_split(two_touching, min_distance=20)
    labels_one, _ = watershed_split(one_alone, min_distance=20)

    n_two = len(set(np.unique(labels_two)) - {0})
    n_one = len(set(np.unique(labels_one)) - {0})
    print(f"two touching disks -> {n_two} instances (expect 2)")
    print(f"one lone disk -> {n_one} instances (expect 1)")
    assert n_two == 2, f"expected watershed to split the touching pair into 2, got {n_two}"
    assert n_one == 1, f"expected watershed to leave the lone disk as 1, got {n_one}"
    print("self-test OK")


if __name__ == "__main__":
    _self_test()
