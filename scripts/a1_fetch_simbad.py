"""Stage a1: fetch every SIMBAD object inside the footprint of the mosaics.

The footprint of each field is split into a grid of tiles in pixel space,
and one cone search per tile is sent to the SIMBAD TAP service. Small tiles
keep each query below the row limit of the service; a tile that still
returns very many rows is split into four smaller cones. The results are
merged on the SIMBAD main identifier, converted to mosaic pixels with the
F475W WCS, and checked for real data at each position (the mosaics have a
stair-shaped footprint, and positions in the empty corners are dropped
later).

Tile results are cached in <out-dir>/simbad_cache/, so an interrupted run
continues where it stopped.

Output: <out-dir>/simbad_catalog_all.csv with the columns
    main_id, otype, otype_label, otype_description, ra, dec, part, x, y,
    in_bounds, has_data, B, V, R, I, J, H, K

Usage:
    python scripts/a1_fetch_simbad.py --mosaic-dir /path/to/mosaics
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pndet.mosaics import mosaic_dir, mosaic_paths  # noqa: E402

GRID = 6               # tiles per field side
TILE_PAD = 1.06        # enlarge tile radius so that neighboring cones overlap
MAX_RETRY = 4
RETRY_WAIT = 5.0       # seconds, doubled after each failure
SPLIT_ROWS = 18000     # a tile returning this many rows may be truncated
MAX_DEPTH = 3
FLUX_COLS = ["B", "V", "R", "I", "J", "H", "K"]


def build_query(ra, dec, radius):
    flux = ", ".join("f.%s" % c for c in FLUX_COLS)
    return """
    SELECT b.main_id, b.ra, b.dec, b.otype,
           o.label AS otype_label, o.description AS otype_description, %s
    FROM basic AS b
    LEFT JOIN otypedef AS o ON b.otype = o.otype
    LEFT JOIN allfluxes AS f ON b.oid = f.oidref
    WHERE CONTAINS(POINT('ICRS', b.ra, b.dec),
                   CIRCLE('ICRS', %.8f, %.8f, %.8f)) = 1
      AND b.ra IS NOT NULL AND b.dec IS NOT NULL
    """ % (flux, ra, dec, radius)


def query_cone(ra, dec, radius):
    from astroquery.simbad import Simbad
    Simbad.ROW_LIMIT = -1
    Simbad.TIMEOUT = 600
    wait, err = RETRY_WAIT, None
    for attempt in range(1, MAX_RETRY + 1):
        try:
            tbl = Simbad.query_tap(build_query(ra, dec, radius))
            if tbl is None or len(tbl) == 0:
                return pd.DataFrame(columns=["main_id", "ra", "dec", "otype", "otype_label",
                                             "otype_description"] + FLUX_COLS)
            df = tbl.to_pandas()
            keep_lower = ("main_id", "ra", "dec", "otype", "otype_label", "otype_description")
            df.columns = [c.lower() if c.lower() in keep_lower else c for c in df.columns]
            return df
        except Exception as e:  # network errors: retry with a longer wait
            err = e
            if attempt < MAX_RETRY:
                print("    query failed (%s), retry in %.0f s" % (type(e).__name__, wait))
                time.sleep(wait)
                wait *= 2
    raise RuntimeError("cone (%.5f, %.5f, r=%.5f) failed: %s" % (ra, dec, radius, err))


def query_adaptive(ra, dec, radius, depth=0):
    """Split a cone into four smaller ones while it may hit the row limit."""
    df = query_cone(ra, dec, radius)
    if len(df) >= SPLIT_ROWS and depth < MAX_DEPTH:
        half = radius / 2.0
        cosd = max(np.cos(np.radians(dec)), 1e-6)
        parts = [query_adaptive(ra + dra / cosd, dec + ddec, half * 1.45, depth + 1)
                 for dra, ddec in [(-half, -half), (half, -half), (-half, half), (half, half)]]
        df = pd.concat(parts, ignore_index=True)
    return df


def tiles(wcs, shape, grid):
    h, w = shape
    xs, ys = np.linspace(0, w, grid + 1), np.linspace(0, h, grid + 1)
    out = []
    for i in range(grid):
        for j in range(grid):
            cx, cy = (xs[i] + xs[i + 1]) / 2, (ys[j] + ys[j + 1]) / 2
            c = wcs.pixel_to_world(cx, cy)
            corner = wcs.pixel_to_world(xs[i], ys[j])
            out.append({"ix": i, "iy": j, "ra": float(c.ra.deg), "dec": float(c.dec.deg),
                        "radius": float(c.separation(corner).deg * TILE_PAD)})
    return out


def has_data(paths, df, box=3):
    """True where at least one band has nonzero data within +-box pixels."""
    found = np.zeros(len(df), bool)
    idx = np.where(df["in_bounds"].values)[0]
    order = idx[np.argsort(df["y"].values[idx])]   # read the memory map in row order
    xs, ys = df["x"].values, df["y"].values
    for path in paths:
        if not os.path.exists(path):
            continue
        with fits.open(path, memmap=True) as h:
            im = h[0].data if h[0].data is not None else h[1].data
            height, width = im.shape
            for k in order:
                xi, yi = int(round(xs[k])), int(round(ys[k]))
                y0, y1 = max(0, yi - box), min(height, yi + box + 1)
                x0, x1 = max(0, xi - box), min(width, xi + box + 1)
                if y1 > y0 and x1 > x0 and np.count_nonzero(np.nan_to_num(im[y0:y1, x0:x1])):
                    found[k] = True
    return found


def process_part(mdir, part, grid, cache_dir, use_cache):
    p475, p814 = mosaic_paths(mdir, part)
    if not os.path.exists(p475):
        print("[-] Part %d: %s not found, skipped" % (part, p475))
        return None
    with fits.open(p475, memmap=True) as h:
        hdr = h[0].header if h[0].header.get("NAXIS", 0) == 2 else h[1].header
        shape, wcs = (hdr["NAXIS2"], hdr["NAXIS1"]), WCS(hdr)
    frames = []
    for t in tiles(wcs, shape, grid):
        cf = os.path.join(cache_dir, "p%d_g%d_%d_%d.csv" % (part, grid, t["ix"], t["iy"]))
        if use_cache and os.path.exists(cf):
            d = pd.read_csv(cf)
        else:
            d = query_adaptive(t["ra"], t["dec"], t["radius"])
            d.to_csv(cf, index=False)
        frames.append(d)
    df = pd.concat(frames, ignore_index=True).drop_duplicates("main_id").reset_index(drop=True)
    x, y = wcs.all_world2pix(df["ra"].values, df["dec"].values, 0)
    df["part"], df["x"], df["y"] = part, x, y
    df["in_bounds"] = (x >= 0) & (x < shape[1]) & (y >= 0) & (y < shape[0])
    df["has_data"] = has_data((p475, p814), df)
    print("[+] Part %d: %d objects, %d inside, %d on data"
          % (part, len(df), int(df.in_bounds.sum()), int(df.has_data.sum())))
    cols = ["main_id", "otype", "otype_label", "otype_description", "ra", "dec",
            "part", "x", "y", "in_bounds", "has_data"] + FLUX_COLS
    return df[[c for c in cols if c in df.columns]]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mosaic-dir", default=None)
    ap.add_argument("--parts", nargs="+", type=int, default=[1, 2, 3, 4])
    ap.add_argument("--grid", type=int, default=GRID)
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--refresh", action="store_true", help="ignore the tile cache")
    a = ap.parse_args()
    mdir = mosaic_dir(a.mosaic_dir)
    cache = os.path.join(a.out_dir, "simbad_cache")
    os.makedirs(cache, exist_ok=True)
    parts = [d for d in (process_part(mdir, p, a.grid, cache, not a.refresh) for p in a.parts)
             if d is not None]
    if not parts:
        raise SystemExit("no field could be processed")
    out = pd.concat(parts, ignore_index=True)
    path = os.path.join(a.out_dir, "simbad_catalog_all.csv")
    out.to_csv(path, index=False)
    pn = out[out.otype.astype(str).str.upper().isin(["PN", "PN?"])]
    print("[+] %s: %d rows, %d PN/PN? on data" % (path, len(out), int(pn.has_data.sum())))


if __name__ == "__main__":
    main()
