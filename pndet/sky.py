"""Pixel positions to sky positions.

The four fields overlap, and evaluation windows around neighboring sources
overlap too, so one object can appear in several windows and fields. To
count it once, all positions are compared on the sky. A position is a unit
vector; two positions closer than an angle r on the sky are closer than the
chord 2 sin(r / 2) as vectors, which lets a k-d tree do the matching.
"""
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from .mosaics import mosaic_paths


class SkyFrame:
    """Converts (part, x, y) mosaic pixels to unit vectors on the sky."""

    def __init__(self, mdir, parts=(1, 2, 3, 4)):
        self.wcs = {}
        for p in parts:
            p475, _ = mosaic_paths(mdir, p)
            with fits.open(p475, memmap=True) as h:
                self.wcs[int(p)] = WCS(h[0].header)

    def unit_vectors(self, part, x, y):
        part, x, y = (np.asarray(v) for v in (part, x, y))
        out = np.full((len(x), 3), np.nan)
        for p in np.unique(part):
            m = part == p
            ra, dec = self.wcs[int(p)].all_pix2world(x[m], y[m], 0)
            a, d = np.radians(ra), np.radians(dec)
            out[m] = np.c_[np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)]
        return out


def chord(arcsec):
    """Chord length between unit vectors separated by `arcsec`."""
    return 2 * np.sin(np.radians(arcsec / 3600.0) / 2)
