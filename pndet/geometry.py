"""Crop geometry: dihedral transforms and label boxes.

Each labeled source is stored once on disk as a square *parent patch*
(512 x 512 pixels, centered on the source). A *crop* (64 or 128 pixels) is cut
from the parent each time the training loader asks for an item, with a random
shift (jitter) and a random element of the dihedral group D4 (rotations by
multiples of 90 degrees, with or without a mirror flip). Both operations move
whole pixels, so no interpolation is involved and the pixel values of a crop
are exactly those of the mosaic.

Positions of all labeled neighbors inside the parent are stored with the
patch ("Neighbors" column of the patch table). This module turns those
positions into boxes in the frame of the transformed crop.
"""
import numpy as np

# The eight elements of D4 as (number of 90-degree rotations, flip).
# A rotation is np.rot90 (counter-clockwise), applied before the optional
# left-right flip.
DIHEDRAL = [(k, f) for f in (False, True) for k in (0, 1, 2, 3)]

# Closed subgroups that can be used as augmentation. A set of 5 or 6
# elements is not closed under composition, so only these three exist.
AUG_GROUPS = {
    "d4": DIHEDRAL,                              # full symmetry group, 8 elements
    "rot": [(k, False) for k in (0, 1, 2, 3)],   # rotations only
    "flip": [(0, False), (0, True)],             # identity and mirror
}


def dihedral_image(img, k, flip):
    """Apply a dihedral transform to a square 2-D image (pure pixel permutation)."""
    if k:
        img = np.rot90(img, k)
    if flip:
        img = np.fliplr(img)
    return np.ascontiguousarray(img)


def dihedral_xy(x, y, n, k, flip):
    """Coordinate counterpart of `dihedral_image` for an n x n image."""
    for _ in range(k):
        x, y = y, (n - 1) - x
    if flip:
        x = (n - 1) - x
    return x, y


def crop_origin(parent_size, crop_size, sx, sy):
    """Upper-left corner of a crop inside its parent.

    The crop is centered on the parent and then shifted by the jitter
    (sx, sy). With zero jitter the source sits at the crop center.
    """
    off = (parent_size - crop_size) // 2
    return off + sx, off + sy


def boxes_from_neighbors(neighbors, sx, sy, k, flip, crop_size, box_radius,
                         parent_size):
    """Label boxes of all neighbors that fall inside a transformed crop.

    neighbors   : list of [x, y, label] in parent pixel coordinates,
                  label 1 = PN, 0 = labeled non-PN ("negative")
    sx, sy      : jitter of the crop
    k, flip     : dihedral transform of the crop
    box_radius  : half side of the square label box (7 -> 14 x 14 pixels)

    Boxes that are cut by the crop edge are clipped to the crop. A box is kept
    if any part of it lies inside the crop.
    """
    x0, y0 = crop_origin(parent_size, crop_size, sx, sy)
    boxes, labels = [], []
    for nx, ny, lab in neighbors:
        fx, fy = dihedral_xy(nx - x0, ny - y0, crop_size, k, flip)
        inside = (fx + box_radius > 0 and fx - box_radius < crop_size
                  and fy + box_radius > 0 and fy - box_radius < crop_size)
        if inside:
            boxes.append([float(max(0.0, fx - box_radius)),
                          float(max(0.0, fy - box_radius)),
                          float(min(float(crop_size), fx + box_radius)),
                          float(min(float(crop_size), fy + box_radius))])
            labels.append(int(lab))
    return boxes, labels


def sample_jitter(rng, radius):
    """Integer shift (sx, sy) drawn uniformly inside a disk of the given radius.

    A disk, not a square: the source position in the crop should not depend
    on the direction of the shift.
    """
    if radius <= 0:
        return 0, 0
    while True:
        sx = int(rng.integers(-radius, radius + 1))
        sy = int(rng.integers(-radius, radius + 1))
        if sx * sx + sy * sy <= radius * radius:
            return sx, sy
