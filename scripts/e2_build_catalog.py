"""Stage e2: merge the members' detections into one ranked candidate list.

    python scripts/e2_build_catalog.py --scan survey/ --patch-root data/patches \
        --simbad data/simbad_catalog_all.csv --out survey/catalog

Steps
-----
1. Per member: detections closer than 15 pixels (0.75") are one object; the
   highest score is kept. Each member then ranks its objects by score.
2. Equal budget. Raw scores of different members are not on one scale, so
   each member contributes the same number of top-ranked objects per area.
   The budget is 200 candidates per 903 windows of step 480 pixels, scaled
   by the number of windows in the region and by (step / 480)^2. It is
   applied separately to the region with UV data and the region without,
   since the UV members only run where UV exists.
3. Rank points: the member's object of rank k among its budget b gets
   1 - (k - 1) / b points (1 for its best object, near 0 for its last).
4. Objects of all members closer than 15 pixels are merged, and their points
   are summed ("rank_sum"). The PN score is 100 * rank_sum / number of
   members. A member that did not find an object adds nothing.
5. Each object gets the SIMBAD type of the nearest catalog object within
   15 pixels, or "none".
6. The discovery list removes objects within 15 pixels of a labeled PN
   (every Positive of the patch table); labeled negatives are kept, since a
   real PN can lie next to a cataloged object.

Outputs: candidates_all.csv.gz (every object) and discovery_list.csv
(known PNe removed), both sorted by rank_sum.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pndet import data as D  # noqa: E402

MATCH_PX = 15.0
DENSITY = 200 / 903.0        # candidates per evaluation window (UV-covered Val windows)
CALIBRATION_STEP = 480
WINDOW = 512


def clusters(xy, r):
    """Connected components of points closer than r."""
    n = len(xy)
    pairs = np.array(list(cKDTree(xy).query_pairs(r=r))) if n > 1 else np.zeros((0, 2), int)
    g = (coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
         if len(pairs) else coo_matrix((n, n)))
    return connected_components(g, directed=False)[1]


def owner_uv(t, uv):
    """UV flag of the window that owns each position (same rule as the scan)."""
    out = np.full(len(t), -1, int)
    for part in np.unique(t["part"].values):
        q = uv[uv.part == part]
        m = np.flatnonzero(t["part"].values == part)
        xs, ys = np.unique(q.x0.values), np.unique(q.y0.values)
        cx, cy = xs + WINDOW / 2.0, ys + WINDOW / 2.0
        ix = np.searchsorted((cx[1:] + cx[:-1]) / 2.0, t["cx"].values[m], side="right")
        iy = np.searchsorted((cy[1:] + cy[:-1]) / 2.0, t["cy"].values[m], side="right")
        flag = dict(zip(zip(q.x0.values.astype(int), q.y0.values.astype(int)), q.uv.values.astype(int)))
        out[m] = [flag.get((int(xs[i]), int(ys[j])), -1) for i, j in zip(ix, iy)]
    if (out < 0).any():
        raise SystemExit("%d objects have no owning window in the UV map" % int((out < 0).sum()))
    return out


def member_objects(raw, name):
    """Step 1: one object per 15 px cluster of a member's detections, best score kept."""
    out = []
    for part, s in raw[raw.member == name].groupby("part"):
        s = s.copy()
        s["cx"], s["cy"] = (s.x0 + s.x1) / 2.0, (s.y0 + s.y1) / 2.0
        s["k"] = clusters(np.c_[s.cx.values, s.cy.values], MATCH_PX)
        out.append(s.loc[s.groupby("k").score.idxmax(), ["part", "cx", "cy", "score"]])
    t = pd.concat(out, ignore_index=True).sort_values("score", ascending=False)
    return t.reset_index(drop=True)


def near(t, targets, r):
    """1 where an object lies within r pixels of a target (same field)."""
    out = np.zeros(len(t), int)
    for part in np.unique(t["part"].values):
        m = t["part"].values == part
        h = targets[targets["part"] == part]
        if not len(h):
            continue
        d, _ = cKDTree(np.c_[h["x"].values, h["y"].values]).query(
            np.c_[t.loc[m, "cx"].values, t.loc[m, "cy"].values], distance_upper_bound=r)
        out[np.flatnonzero(m)[np.isfinite(d)]] = 1
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan", required=True, help="output folder of e1_survey_scan.py")
    ap.add_argument("--patch-root", default="data/patches")
    ap.add_argument("--simbad", default="data/simbad_catalog_all.csv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    settings = json.load(open(os.path.join(a.scan, "scan_settings.json"), encoding="utf-8"))
    members, step = settings["members"], int(settings["step"])
    parts = sorted(int(f[4:-11]) for f in os.listdir(a.scan) if f.endswith("_raw.csv.gz"))
    raw = pd.concat([pd.read_csv(os.path.join(a.scan, "part%d_raw.csv.gz" % p)) for p in parts])
    uv = pd.concat([pd.read_csv(os.path.join(a.scan, "part%d_uv.csv.gz" % p)) for p in parts])

    windows = {1: int(uv.uv.sum()), 0: int((uv.uv == 0).sum())}
    area = (step / float(CALIBRATION_STEP)) ** 2
    budget = {r: int(round(DENSITY * n * area)) for r, n in windows.items()}
    print("[budget] UV region %d windows -> %d per member; no-UV region %d windows -> %d"
          % (windows[1], budget[1], windows[0], budget[0]))

    pooled = []
    for name in members:
        t = member_objects(raw, name)
        t["uv"] = owner_uv(t, uv)
        for region in (1, 0):
            s = t[t.uv == region].head(budget[region]).copy()   # already sorted by score
            if not len(s):
                continue
            s["rank"] = np.arange(1, len(s) + 1)
            s["points"] = 1.0 - (s["rank"] - 1.0) / float(budget[region])
            s["member"] = name
            pooled.append(s)
    A = pd.concat(pooled, ignore_index=True)

    objects = []
    for part, s in A.groupby("part"):
        s = s.reset_index(drop=True)
        s["oid"] = ["%d_%d" % (part, k) for k in clusters(np.c_[s.cx.values, s.cy.values], MATCH_PX)]
        pts = s.pivot_table(index="oid", columns="member", values="points", aggfunc="max")
        rank = s.pivot_table(index="oid", columns="member", values="rank", aggfunc="min")
        rank.columns = ["rank_" + c for c in rank.columns]
        o = pts.join(rank).join(s.groupby("oid")[["cx", "cy"]].mean()) \
               .join(s.groupby("oid").score.max().rename("max_score"))
        o["part"] = part
        objects.append(o.reset_index())
    N = pd.concat(objects, ignore_index=True)
    for name in members:
        N[name] = N[name].fillna(0.0) if name in N else 0.0
    P = N[members].values
    N["votes"] = (P > 0).sum(axis=1)
    N["rank_sum"] = P.sum(axis=1)
    N["pn_score"] = 100.0 * N["rank_sum"] / float(len(members))
    N["uv"] = owner_uv(N, uv)

    cat = pd.read_csv(a.simbad)
    cat = cat[cat.in_bounds == True]                                    # noqa: E712
    N["simbad_type"] = "none"
    for part in np.unique(N["part"].values):
        m = N["part"].values == part
        h = cat[cat.part == part]
        if not len(h):
            continue
        d, i = cKDTree(np.c_[h.x.values, h.y.values]).query(
            np.c_[N.loc[m, "cx"].values, N.loc[m, "cy"].values], distance_upper_bound=MATCH_PX)
        lab = np.array(["none"] * int(m.sum()), dtype=object)
        ok = np.isfinite(d)
        lab[ok] = h.otype.astype(str).str.strip().values[i[ok].astype(int)]
        N.loc[m, "simbad_type"] = lab

    table = D.read_patch_table(a.patch_root)
    pos = table[table["class"] == "Positive"].drop_duplicates(["part", "center_x", "center_y"])
    N["labeled_pn"] = near(N, pos.rename(columns={"center_x": "x", "center_y": "y"}), MATCH_PX)

    N = N.sort_values("rank_sum", ascending=False).reset_index(drop=True)
    N["rank_all"] = np.arange(1, len(N) + 1)
    os.makedirs(a.out, exist_ok=True)
    N.to_csv(os.path.join(a.out, "candidates_all.csv.gz"), index=False)
    disc = N[N.labeled_pn == 0].copy()
    disc["discovery_rank"] = np.arange(1, len(disc) + 1)
    disc.to_csv(os.path.join(a.out, "discovery_list.csv"), index=False)
    print("[+] %d objects, %d after removing labeled PNe" % (len(N), len(disc)))


if __name__ == "__main__":
    main()
