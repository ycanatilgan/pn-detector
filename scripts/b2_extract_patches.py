"""Stage b2: one 4-band parent patch per labeled source.

For every source of data/processed_coordinates.csv a (4, 512, 512) float32
array centered on the source is written as .npy:

    0  F814W   1  F475W   2  F336W   3  F275W     (see pndet/stretch.py)

The parent patch is larger than any training crop (64 or 128 pixels) plus
its jitter, so crops can be cut from it at load time, and it is also the
evaluation window. Sources closer than 256 pixels to a mosaic edge are
skipped. If no UV visit covers a source, the UV channels are NaN and the
patch is flagged; models that read UV never use such patches.

The patch table (<out>/patches.csv) lists every patch with its labeled
neighbors (all positives and negatives whose 14 px box reaches into the
parent), which become the label boxes of the crops.

Usage:
    python scripts/b2_extract_patches.py --mosaic-dir /path/to/mosaics \
        --uv-index data/uv_visit_index.json
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pndet import uv as UV  # noqa: E402
from pndet.mosaics import WindowCutter, mosaic_dir  # noqa: E402

PARENT = 512
BOX_RADIUS = 7


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mosaic-dir", default=None)
    ap.add_argument("--coords", default="data/processed_coordinates.csv")
    ap.add_argument("--uv-index", default="data/uv_visit_index.json")
    ap.add_argument("--uv-shifts", default=None, help="optional per-visit shift table (JSON)")
    ap.add_argument("--out", default="data/patches")
    ap.add_argument("--limit", type=int, default=0, help="only the first N sources (test run)")
    a = ap.parse_args()

    df = pd.read_csv(a.coords)
    if a.limit:
        df = df.head(a.limit)
    cutter = WindowCutter(mosaic_dir(a.mosaic_dir), PARENT, UV.load_index(a.uv_index),
                          UV.load_shifts(a.uv_shifts))
    os.makedirs(os.path.join(a.out, "npy"), exist_ok=True)
    half = PARENT // 2
    rows, skipped, t0 = [], 0, time.time()
    for part in sorted(df["Part"].unique()):
        d = df[df["Part"] == part]
        px, py, cls = d["X"].values, d["Y"].values, d["Class"].values
        for i, r in enumerate(d.itertuples(index=False)):
            if np.isnan(r.X) or np.isnan(r.Y):
                continue
            cx, cy = int(round(r.X)), int(round(r.Y))
            opt = cutter.optical(int(part), cx, cy)
            if opt is None:              # too close to the mosaic edge
                skipped += 1
                continue
            got = cutter.add_uv(opt)
            # Labeled neighbors whose box can reach into the parent.
            x1, y1 = cx - half, cy - half
            reach = half + BOX_RADIUS
            near = (np.abs(px - cx) <= reach) & (np.abs(py - cy) <= reach)
            neighbors = [[float(x - x1), float(y - y1), 1 if c == "Positive" else 0]
                         for x, y, c in zip(px[near], py[near], cls[near])]
            safe = re.sub(r"[^A-Za-z0-9]", "_", str(r.Name))
            fname = os.path.join("npy", "P%d_%s_%s.npy" % (part, "Pos" if r.Class == "Positive"
                                                           else "Neg", safe))
            np.save(os.path.join(a.out, fname), got["array"])
            info = got["info"]
            rows.append({"file": fname, "source_id": r.Name, "class": r.Class, "part": int(part),
                         "center_x": cx, "center_y": cy, "parent_size": PARENT,
                         "neighbors": json.dumps(neighbors),
                         "uv_f336_missing": info["f336"]["missing"],
                         "uv_f275_missing": info["f275"]["missing"],
                         "uv_f336_visit": info["f336"]["visit"],
                         "uv_f275_visit": info["f275"]["visit"]})
            if len(rows) % 500 == 0:
                print("  %d patches, %.1f min" % (len(rows), (time.time() - t0) / 60))
    cutter.close()
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(a.out, "patches.csv"), index=False)
    uv_ok = ((table.uv_f336_missing == 0) & (table.uv_f275_missing == 0)).sum()
    print("[+] %d patches (%d with both UV bands), %d skipped at the edge"
          % (len(table), uv_ok, skipped))
    print("[+] %s" % os.path.join(a.out, "patches.csv"))


if __name__ == "__main__":
    main()
