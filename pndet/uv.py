"""UV data: visit index, per-visit alignment and resampling onto the mosaic grid.

The optical bands come from two large mosaics per field. The UV bands
(WFC3/UVIS F336W and F275W) are used as individual visit products from the
Hubble Advanced Products (HAP), because no UV mosaic on the same grid exists.
For every parent patch or survey window we therefore look up which visit
covers the position, and copy the UV pixels onto the 512 x 512 optical grid.

Resampling is nearest-neighbor: every output pixel is one real UV pixel,
with no smoothing. For each output pixel the sky position is
computed from the mosaic WCS and converted to a UV pixel position with the
visit WCS.

Per-visit alignment
-------------------
The UV visits can be offset from the mosaics by a fraction of a pixel, by a
different amount in each visit. An optional table with one (dy, dx) shift per
visit corrects this (--uv-shifts in stages b2 and e1):

    {"shifts": {"<visit file name>": {"dy": 0.71, "dx": -0.42}, ...}}

The shift is added to the UV pixel coordinate *before* rounding to the
nearest pixel, so a 0.7 pixel shift is corrected as 0.7 pixel and the image
itself is never interpolated. Visits without a shift are used unshifted.

Coverage rule
-------------
A visit is used only if at least 99% of the output pixels fall inside the
visit and at least 99% of them have nonzero weight (WHT extension), and if all
copied values are finite. If several visits pass, the one with the longest
exposure is used. If none passes, the band is missing for that patch and its
channel is NaN.
"""
import glob
import json
import os

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

UV_BANDS = (("F336W", "f336"), ("F275W", "f275"))
# Ratio of pixel scales used to size the search margin: a window of n mosaic
# pixels spans about n * SCALE_RATIO visit pixels. The constant only decides
# how far from a visit edge a position must lie to be searched in that visit
# (the coverage rule below then decides).
SCALE_RATIO = 0.0409 / 0.0396
MIN_COVERAGE = 0.99


def _sci_index(hdul):
    """Index of the science extension: [1] SCI in HAP products, 0 for single-HDU files."""
    return 0 if len(hdul) == 1 else 1


def build_index(uv_dir):
    """Read the sky footprint of every UV visit file once.

    Expects <uv_dir>/F336W/*.fits and <uv_dir>/F275W/*.fits. Returns a list of
    dicts with the file path, its size and the RA/Dec range of its corners.
    """
    records = []
    for band, _ in UV_BANDS:
        paths = sorted(glob.glob(os.path.join(uv_dir, band, "*.fits")))
        print("[uv index] %s: %d files" % (band, len(paths)))
        for path in paths:
            with fits.open(path, memmap=True) as h:
                hdr = h[_sci_index(h)].header
                w = WCS(hdr)
                ny, nx = hdr["NAXIS2"], hdr["NAXIS1"]
                ra, dec = w.all_pix2world([0, nx - 1, nx - 1, 0], [0, 0, ny - 1, ny - 1], 0)
                records.append({
                    "band": band, "path": path, "nx": int(nx), "ny": int(ny),
                    "ra_min": float(np.min(ra)), "ra_max": float(np.max(ra)),
                    "dec_min": float(np.min(dec)), "dec_max": float(np.max(dec)),
                    "exptime": float(h[0].header.get("EXPTIME", np.nan)),
                })
    return records


def load_index(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_shifts(path):
    """Per-visit (dy, dx) shifts keyed by file name. No path -> no shifts."""
    if not path:
        return {}
    if not os.path.exists(path):
        raise SystemExit("UV shift table not found: %s" % path)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    shifts = data.get("shifts", data)
    print("[uv] shift table loaded for %d visits" % len(shifts))
    return shifts


def find_visits(index, ra, dec, band, margin_px):
    """Visits of one band that contain (ra, dec) at least margin_px from their edge.

    A coarse RA/Dec box test is followed by the exact pixel test with the
    visit WCS. The result is sorted by exposure time, longest first.
    """
    found = []
    for rec in index:
        if rec["band"] != band:
            continue
        if not (rec["ra_min"] - 1e-3 <= ra <= rec["ra_max"] + 1e-3
                and rec["dec_min"] - 1e-3 <= dec <= rec["dec_max"] + 1e-3):
            continue
        try:
            with fits.open(rec["path"], memmap=True) as h:
                x, y = WCS(h[_sci_index(h)].header).all_world2pix(ra, dec, 0)
        except Exception:
            continue
        x, y = float(x), float(y)
        if margin_px <= x < rec["nx"] - margin_px and margin_px <= y < rec["ny"] - margin_px:
            found.append(rec)
    found.sort(key=lambda r: -(r["exptime"] or 0))
    return found


class VisitCache:
    """Keeps a limited number of visit files open (memory maps) with their WCS."""

    MAX_OPEN = 24

    def __init__(self):
        self._open, self._order, self._wcs = {}, [], {}

    def hdul(self, path):
        if path in self._open:
            self._order.remove(path)
            self._order.append(path)
            return self._open[path]
        while len(self._order) >= self.MAX_OPEN:
            try:
                self._open.pop(self._order.pop(0)).close()
            except Exception:
                pass
        h = fits.open(path, memmap=True)
        self._open[path] = h
        self._order.append(path)
        return h

    def wcs(self, path):
        if path not in self._wcs:
            h = self.hdul(path)
            self._wcs[path] = WCS(h[_sci_index(h)].header)
        return self._wcs[path]

    def close(self):
        for h in self._open.values():
            try:
                h.close()
            except Exception:
                pass
        self._open, self._order = {}, []


def resample_visit(cache, rec, target_wcs, n, shifts, min_coverage=MIN_COVERAGE):
    """Copy one UV visit onto an n x n grid described by target_wcs.

    Returns (image, (dy, dx, shifted)) or None if the coverage rule fails.
    """
    h = cache.hdul(rec["path"])
    w_uv = cache.wcs(rec["path"])
    if len(h) == 1:
        data, weight = h[0].data, None
    else:
        data, weight = h[1].data, h[2].data
    s = shifts.get(os.path.basename(rec["path"]))
    dy = float(s["dy"]) if s else 0.0
    dx = float(s["dx"]) if s else 0.0

    gy, gx = np.mgrid[0:n, 0:n]
    ra, dec = target_wcs.all_pix2world(gx.ravel(), gy.ravel(), 0)
    ux, uy = w_uv.all_world2pix(ra, dec, 0)
    ux = np.rint(ux + dx).astype(np.int64)
    uy = np.rint(uy + dy).astype(np.int64)
    ny, nx = data.shape
    inside = (ux >= 0) & (ux < nx) & (uy >= 0) & (uy < ny)
    if inside.mean() < min_coverage:
        return None
    wt = np.zeros(n * n, np.float32)
    if weight is None:
        v = np.asarray(data[uy[inside], ux[inside]], dtype=np.float32)
        wt[inside] = (np.isfinite(v) & (v != 0)).astype(np.float32)
    else:
        wt[inside] = weight[uy[inside], ux[inside]]
    if (wt > 0).mean() < min_coverage:
        return None
    out = np.zeros(n * n, np.float32)
    out[inside] = data[uy[inside], ux[inside]]
    out = out.reshape(n, n)
    if not np.isfinite(out).all():
        return None
    return out, (dy, dx, bool(s))


def uv_channels(cache, index, shifts, mosaic_wcs, x1, y1, cx, cy, n):
    """F336W and F275W images for the n x n window whose corner is (x1, y1).

    Returns (f336, f275, info). A band without a usable visit is returned as
    None; `info` records the visit file, exposure time and shift per band.
    """
    local = mosaic_wcs.deepcopy()
    local.wcs.crpix = [mosaic_wcs.wcs.crpix[0] - x1, mosaic_wcs.wcs.crpix[1] - y1]
    ra, dec = mosaic_wcs.all_pix2world(cx, cy, 0)
    margin = int(np.ceil((n // 2) * SCALE_RATIO)) + 8
    images, info = {}, {}
    for band, key in UV_BANDS:
        images[key] = None
        info[key] = {"visit": "", "exptime": np.nan, "missing": 1,
                     "dy": np.nan, "dx": np.nan, "shifted": 0}
        for rec in find_visits(index, float(ra), float(dec), band, margin):
            got = resample_visit(cache, rec, local, n, shifts)
            if got is not None:
                images[key], (dy, dx, shifted) = got
                info[key] = {"visit": os.path.basename(rec["path"]),
                             "exptime": rec["exptime"], "missing": 0,
                             "dy": dy, "dx": dx, "shifted": int(shifted)}
                break
    return images["f336"], images["f275"], info
