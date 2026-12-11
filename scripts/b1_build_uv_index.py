"""Stage b1: index of the UV visit files (sky footprint of each file).

Expects the HAP visit products of F336W and F275W in
    <uv-dir>/F336W/*.fits
    <uv-dir>/F275W/*.fits
and writes their footprints to data/uv_visit_index.json, so later stages can
find the visits that cover a position without opening every file.

An optional per-visit shift table is given to the later stages with
--uv-shifts (see pndet/uv.py).

Usage:
    python scripts/b1_build_uv_index.py --uv-dir /path/to/uv_visits
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pndet import uv as UV  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--uv-dir", required=True)
    ap.add_argument("--out", default="data/uv_visit_index.json")
    a = ap.parse_args()
    records = UV.build_index(a.uv_dir)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=0)
    print("[+] %s: %d visit files" % (a.out, len(records)))


if __name__ == "__main__":
    main()
