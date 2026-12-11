"""Optical mosaics and 4-band windows.

The survey area is covered by four fields ("Parts"), each with two mosaics on
the same pixel grid (0.05 arcsec per pixel):

    Part{p}.fits                       F475W, defines the grid and the WCS
    F814_Part{p}_aligned_final.fits    F814W, resampled onto the F475W grid

The folder that holds them is given with --mosaic-dir or the environment
variable PN_MOSAIC_DIR. File name patterns can be changed with --f475-pattern
and --f814-pattern where a script offers them.

`WindowCutter` cuts a (4, n, n) array at any mosaic position: the two optical
bands from the mosaics and the two UV bands from the visits (`uv.py`). Patch
extraction (stage b) and the survey (stage e) both use it, so the survey
windows are built exactly like the training data.
"""
import os

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from . import uv as UV

F475_PATTERN = "Part{p}.fits"
F814_PATTERN = "F814_Part{p}_aligned_final.fits"
PARTS = (1, 2, 3, 4)


def mosaic_dir(arg=None):
    """Mosaic folder from the argument or PN_MOSAIC_DIR; stop with a clear message if missing."""
    d = arg or os.environ.get("PN_MOSAIC_DIR")
    if not d or not os.path.isdir(d):
        raise SystemExit("Mosaic folder not found (%r). Give --mosaic-dir or set "
                         "PN_MOSAIC_DIR." % d)
    return d


def mosaic_paths(mdir, part, f475_pattern=F475_PATTERN, f814_pattern=F814_PATTERN):
    return (os.path.join(mdir, f475_pattern.format(p=part)),
            os.path.join(mdir, f814_pattern.format(p=part)))


class WindowCutter:
    """Cuts 4-band (F814W, F475W, F336W, F275W) windows from the mosaics and UV visits."""

    def __init__(self, mdir, n=512, uv_index=None, uv_shifts=None,
                 f475_pattern=F475_PATTERN, f814_pattern=F814_PATTERN):
        self.mdir = mdir
        self.n = int(n)
        self.half = self.n // 2
        self.uv_index = uv_index or []
        self.uv_shifts = uv_shifts or {}
        self.cache = UV.VisitCache()
        self.f475_pattern, self.f814_pattern = f475_pattern, f814_pattern
        self._parts = {}

    def _part(self, part):
        """(F475W HDU list, F814W HDU list, WCS of the F475W mosaic) or None."""
        if part not in self._parts:
            p475, p814 = mosaic_paths(self.mdir, part, self.f475_pattern, self.f814_pattern)
            if not (os.path.exists(p475) and os.path.exists(p814)):
                self._parts[part] = None
            else:
                h4 = fits.open(p475, memmap=True)
                h8 = fits.open(p814, memmap=True)
                self._parts[part] = (h4, h8, WCS(h4[0].header))
        return self._parts[part]

    def shape(self, part):
        m = self._part(part)
        return None if m is None else m[0][0].data.shape

    def wcs(self, part):
        m = self._part(part)
        return None if m is None else m[2]

    def optical(self, part, cx, cy):
        """F814W and F475W around pixel (cx, cy). None if the window leaves the mosaic.

        NaN pixels (outside the mosaic footprint) become 0.
        """
        m = self._part(part)
        if m is None:
            return None
        h4, h8, w = m
        cx, cy = int(round(float(cx))), int(round(float(cy)))
        x1, y1 = cx - self.half, cy - self.half
        x2, y2 = cx + self.half, cy + self.half
        height, width = h4[0].data.shape
        if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
            return None
        f475 = np.nan_to_num(np.asarray(h4[0].data[y1:y2, x1:x2], dtype=np.float32))
        f814 = np.nan_to_num(np.asarray(h8[0].data[y1:y2, x1:x2], dtype=np.float32))
        return {"f814": f814, "f475": f475, "part": part, "cx": cx, "cy": cy,
                "x1": x1, "y1": y1, "wcs": w}

    def add_uv(self, opt):
        """Complete an `optical` result to a (4, n, n) array.

        Returns a dict with "array", "uv" (True if both UV bands have data)
        and "info" (visit per band). Missing UV bands are NaN.
        """
        f336, f275, info = UV.uv_channels(self.cache, self.uv_index, self.uv_shifts,
                                          opt["wcs"], opt["x1"], opt["y1"],
                                          opt["cx"], opt["cy"], self.n)
        empty = np.full((self.n, self.n), np.nan, np.float32)
        arr = np.stack([opt["f814"], opt["f475"],
                        f336 if f336 is not None else empty,
                        f275 if f275 is not None else empty]).astype(np.float32)
        return {"array": arr, "uv": f336 is not None and f275 is not None, "info": info}

    def cut(self, part, cx, cy):
        opt = self.optical(part, cx, cy)
        return None if opt is None else self.add_uv(opt)

    def close(self):
        for v in self._parts.values():
            if v:
                v[0].close()
                v[1].close()
        self._parts.clear()
        self.cache.close()
