"""Stage a3: find each cataloged PN on the HST image and correct its position.

Catalog positions of the PNe come from ground-based surveys and are offset
from the HST mosaics by about 10 pixels (0.5") on average. A PN must be
labeled at the right pixel, so we look for it on the F475W image:

  1. Expected F475W magnitude from the [O III] magnitude,
     F475W = -0.224 + 1.0187 * m5007   (Veyette et al. 2014).
  2. Local maxima of the smoothed F475W image within R = 25 px (1.25") of
     the catalog position.
  3. Aperture photometry (radius 3 px, sky annulus 45-70 px); peaks with
     S/N < 5 are dropped.
  4. Peaks whose magnitude lies within +-0.5 mag of the expected one are
     candidates.
  5. One candidate: the position moves there ("single").
     No candidate or several candidates: the PN is not used.

Color is measured and written out but never used to choose, so the labels
do not inherit a color selection.

Input:  data/pn_master.csv (stage a2)
Output: data/pn_master_recentered.csv

Usage:
    python scripts/a3_recenter_pne.py --mosaic-dir /path/to/mosaics
"""
import argparse
import gc
import os
import sys

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.ndimage import gaussian_filter, maximum_filter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pndet.mosaics import mosaic_dir, mosaic_paths  # noqa: E402

VEY_A, VEY_B = -0.224, 1.0187     # F475W = A + B * m5007 (Veyette et al. 2014)
RADIUS = 25                       # search radius in pixels
TOL = 0.5                         # magnitude tolerance
ZP = 25.756                       # F475W zero point of the mosaic counts
AP_R = 3                          # aperture radius in pixels
BG_IN, BG_OUT = 45, 70            # sky annulus in pixels
SNR_MIN = 5.0
PEAK_SIZE = 5                     # window of the local-maximum filter
SMOOTH = 1.0                      # Gaussian smoothing before peak finding (pixels)
PIXEL_SCALE = 0.05                # arcsec per pixel


def cutout(i475, i814, cx, cy, box):
    """Square cutout around (cx, cy) with sky level and noise of both bands."""
    h, w = i475.shape
    y0, y1 = max(0, cy - box), min(h, cy + box)
    x0, x1 = max(0, cx - box), min(w, cx + box)
    a = np.nan_to_num(i475[y0:y1, x0:x1].astype(np.float32))
    b = np.nan_to_num(i814[y0:y1, x0:x1].astype(np.float32))
    if a.shape != (2 * box, 2 * box):
        return None
    yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    rr = np.hypot(yy - box, xx - box)
    ann = (rr > BG_IN) & (rr < BG_OUT)
    bg4, bg8 = np.median(a[ann]), np.median(b[ann])
    mad4 = 1.4826 * np.median(np.abs(a[ann] - bg4)) + 1e-12
    mad8 = 1.4826 * np.median(np.abs(b[ann] - bg8)) + 1e-12
    return dict(a=a, b=b, yy=yy, xx=xx, rr=rr, bg4=bg4, bg8=bg8, mad4=mad4, mad8=mad8, box=box)


def aperture(c, oy, ox):
    """Fluxes and S/N of both bands in the aperture centered at (oy, ox)."""
    m = np.hypot(c["yy"] - oy, c["xx"] - ox) <= AP_R
    n = m.sum()
    f4 = float(c["a"][m].sum() - c["bg4"] * n)
    f8 = float(c["b"][m].sum() - c["bg8"] * n)
    norm = np.sqrt(np.pi * AP_R ** 2)
    return f4, f8, f4 / (c["mad4"] * norm), f8 / (c["mad8"] * norm)


def candidates(c, expected, radius, tol, zp):
    sm = gaussian_filter(c["a"], SMOOTH)
    peaks = (maximum_filter(sm, size=PEAK_SIZE) == sm) & (c["rr"] <= radius)
    box, out = c["box"], []
    for oy, ox in zip(*np.nonzero(peaks)):
        f4, f8, s4, s8 = aperture(c, oy, ox)
        if f4 <= 0 or s4 < SNR_MIN:
            continue
        mag = -2.5 * np.log10(f4) + zp
        if abs(mag - expected) > tol:
            continue
        out.append(dict(dx=float(ox - box), dy=float(oy - box),
                        d=float(np.hypot(oy - box, ox - box)), mag=float(mag),
                        dmag=float(mag - expected), snr475=float(s4), snr814=float(s8),
                        color=float(-2.5 * np.log10(f4 / f8)) if f8 > 0 else np.nan))
    return sorted(out, key=lambda z: z["d"])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mosaic-dir", default=None)
    ap.add_argument("--input", default="data/pn_master.csv")
    ap.add_argument("--output", default="data/pn_master_recentered.csv")
    ap.add_argument("--radius", type=float, default=RADIUS)
    ap.add_argument("--tol", type=float, default=TOL)
    ap.add_argument("--zp", type=float, default=ZP)
    a = ap.parse_args()
    mdir = mosaic_dir(a.mosaic_dir)
    box = int(max(BG_OUT + 10, a.radius + 20))

    df = pd.read_csv(a.input).dropna(subset=["m5007", "x_image", "y_image"]).reset_index(drop=True)
    print("[+] %d PNe with m5007" % len(df))
    rows = []
    for part in sorted(df["part"].unique()):
        p475, p814 = mosaic_paths(mdir, int(part))
        if not (os.path.exists(p475) and os.path.exists(p814)):
            print("[-] Part %d: mosaics missing, skipped" % part)
            continue
        h4, h8 = fits.open(p475, memmap=True), fits.open(p814, memmap=True)
        i4, i8 = h4[0].data, h8[0].data
        for _, r in df[df["part"] == part].iterrows():
            rec = dict(Name=r["Name"], part=int(part), m5007=float(r["m5007"]),
                       x_catalog=float(r["x_image"]), y_catalog=float(r["y_image"]))
            expected = VEY_A + VEY_B * float(r["m5007"])
            c = cutout(i4, i8, int(round(r.x_image)), int(round(r.y_image)), box)
            if c is None:
                rec["decision"] = "edge"
            else:
                cands = candidates(c, expected, a.radius, a.tol, a.zp)
                rec["n_candidates"] = len(cands)
                if len(cands) == 1:
                    z = cands[0]
                    rec.update(decision="single",
                               x_image=round(float(r["x_image"]) + z["dx"], 2),
                               y_image=round(float(r["y_image"]) + z["dy"], 2),
                               shift_px=round(z["d"], 2), f475=round(z["mag"], 3),
                               dmag=round(z["dmag"], 3), color=z["color"],
                               snr475=round(z["snr475"], 1), snr814=round(z["snr814"], 1))
                else:
                    rec["decision"] = "none" if not cands else "several"
            rows.append(rec)
        del i4, i8
        h4.close()
        h8.close()
        gc.collect()   # release the large memory maps before the next field
    out = pd.DataFrame(rows)
    out.to_csv(a.output, index=False)
    print(out["decision"].value_counts().to_string())
    print("[+] %s" % a.output)


if __name__ == "__main__":
    main()
