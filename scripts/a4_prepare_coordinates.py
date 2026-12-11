"""Stage a4: the labeled sources, positives (PNe) and negatives (non-PNe).

Positives
---------
A PN is used if its position on the HST image is known, in this order:
  1. an HST position given to stage a2 (--dolphot-positions), or
  2. a position found by stage a3 with a single candidate.
Other PNe are not used.

Negatives
---------
SIMBAD objects of any type except PN and PN? that lie on real data. Objects
closer than 200 pixels (10") to any positive are removed, so a crop around a
negative never contains a labeled PN. Types listed with --exclude are removed
as well; the labeled set of the paper uses --exclude EmO (emission-line
objects). The pool is then sampled down to
--neg-target objects, keeping the variety of types: every type first gets an
equal share, and the rest is drawn at random.

Output: data/processed_coordinates.csv with Name, RA, DEC, Part, Class, X, Y, typ

Usage:
    python scripts/a4_prepare_coordinates.py --exclude EmO
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

MASTER = "data/pn_master.csv"
RECENTERED = "data/pn_master_recentered.csv"
SIMBAD = "data/simbad_catalog_all.csv"
OUTPUT = "data/processed_coordinates.csv"
NEG_TARGET = 8000
MIN_SEP = 200
SEED = 42


def positives():
    m = pd.read_csv(MASTER)
    r = pd.read_csv(RECENTERED)[["Name", "decision", "x_image", "y_image"]]
    m = m.merge(r.rename(columns={"x_image": "x_a3", "y_image": "y_a3"}), on="Name", how="left")
    hst = m["x_dolphot"].notna() & m["y_dolphot"].notna()
    a3 = (m["decision"] == "single") & m["x_a3"].notna()
    m["X"] = np.where(hst, m["x_dolphot"], np.where(a3, m["x_a3"], np.nan))
    m["Y"] = np.where(hst, m["y_dolphot"], np.where(a3, m["y_a3"], np.nan))
    p = m[hst | a3]
    print("[+] positives: %d (HST position %d, stage a3 %d)"
          % (len(p), int(hst.sum()), int((a3 & ~hst).sum())))
    return pd.DataFrame({"Name": p["Name"].astype(str).str.strip(), "RA": p["ra"],
                         "DEC": p["dec"], "Part": p["part"].astype(int), "Class": "Positive",
                         "X": p["X"], "Y": p["Y"], "typ": "PN"})


def negatives(exclude):
    c = pd.read_csv(SIMBAD)
    c = c[c["has_data"] == True]                                     # noqa: E712
    c = c[~c["otype"].astype(str).str.upper().isin(["PN", "PN?"])]
    if exclude:
        c = c[~c["otype"].astype(str).isin(set(exclude))]
    out = pd.DataFrame({"Name": c["main_id"].astype(str).str.strip(), "RA": c["ra"],
                        "DEC": c["dec"], "Part": c["part"].astype(int), "Class": "Negative",
                        "X": c["x"], "Y": c["y"], "typ": c["otype"]}).dropna(subset=["X", "Y"])
    print("[+] negative pool: %d" % len(out))
    return out


def far_from_positives(neg, pos, min_sep):
    keep = []
    for part in sorted(neg["Part"].unique()):
        n, p = neg[neg["Part"] == part], pos[pos["Part"] == part]
        if not len(p):
            keep.append(n)
            continue
        d, _ = cKDTree(np.c_[p["X"], p["Y"]]).query(np.c_[n["X"], n["Y"]])
        keep.append(n[d >= min_sep])
    out = pd.concat(keep, ignore_index=True)
    print("[+] negatives at least %d px from a positive: %d" % (min_sep, len(out)))
    return out


def sample_by_type(neg, target, seed=SEED):
    """Equal share per type first, then fill up at random."""
    if len(neg) <= target:
        return neg
    types = neg["typ"].unique()
    per = max(1, target // len(types))
    parts = [g.sample(n=per, random_state=seed) if len(g) > per else g
             for g in (neg[neg["typ"] == t] for t in types)]
    s = pd.concat(parts)
    rest = target - len(s)
    if rest > 0:
        left = neg.drop(s.index)
        s = pd.concat([s, left.sample(n=min(rest, len(left)), random_state=seed)])
    return s.sample(frac=1, random_state=seed).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--neg-target", type=int, default=NEG_TARGET)
    ap.add_argument("--min-sep", type=float, default=MIN_SEP)
    ap.add_argument("--exclude", nargs="*", default=[], help="SIMBAD types removed from the negatives")
    ap.add_argument("--output", default=OUTPUT)
    a = ap.parse_args()
    for f in (MASTER, RECENTERED, SIMBAD):
        if not os.path.exists(f):
            raise SystemExit("%s not found; run the earlier stages first" % f)
    pos = positives()
    neg = sample_by_type(far_from_positives(negatives(a.exclude), pos, a.min_sep), a.neg_target)
    df = pd.concat([pos, neg], ignore_index=True)
    # Two catalog entries at the same pixel: keep one, the positive if any.
    df["_order"] = (df["Class"] != "Positive").astype(int)
    df = (df.sort_values(["Part", "X", "Y", "_order"])
            .drop_duplicates(subset=["Part", "X", "Y"], keep="first")
            .drop(columns="_order").reset_index(drop=True))
    df.to_csv(a.output, index=False)
    print(pd.crosstab(df["Part"], df["Class"], margins=True).to_string())
    print("[+] %s: %d sources" % (a.output, len(df)))


if __name__ == "__main__":
    main()
