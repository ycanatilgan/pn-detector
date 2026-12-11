"""Stage b3: balanced spatial split into Train (68%), Val (12%) and Test (20%).

Spatial groups
--------------
Sources of one field closer than 270 pixels (13.5") on both axes are linked,
and every connected group goes into one part as a whole, so a training crop
never contains a validation or test source.

Balancing
---------
The parts are built by a deterministic search that moves single groups
between parts, or swaps two groups, and keeps a change only if it lowers
the cost

    J = sum over constraints of SMD^2  +  0.1 * share penalty,

where SMD is the standardized mean difference of a quantity between Train
and Val or Test. The quantities are, for PNe: m5007, F475W and F814W flux
(asinh), color, concentration F(r<=2)/F(r<=5) as a proxy of the point-spread
function, sky level, number of labeled neighbors and deprojected distance
from the galaxy center; for negatives the same without m5007, plus the
share of each SIMBAD type. Every quantity is balanced twice, on all patches
and on the patches with UV coverage (the evaluation set). The search stops
after 20 000 proposals in a row without improvement.

Acceptance: shares within 0.01 of the targets, PN and UV shares within
0.005 and 0.01 of the totals, every |SMD| < 0.10, Kolmogorov-Smirnov
p > 0.05 for m5007, and chi-square p > 0.05 for the negative types. If a seed
fails, the next one is tried (at most 10); the first accepted split is used.

The split is written into the patch table (columns "group" and "split").

Usage:
    python scripts/b3_spatial_split.py --patch-root data/patches
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pndet import data as D  # noqa: E402

GROUP_DIST = 270.0
TARGET = {"Train": 0.68, "Val": 0.12, "Test": 0.20}
PARTS = ("Train", "Val", "Test")
TOL_SHARE, TOL_PN, TOL_UV = 0.01, 0.005, 0.01
SMD_MAX, KS_P, CHI_P = 0.10, 0.05, 0.05
SEED, N_SEEDS, PATIENCE = 20260926, 10, 20000
MIN_TYPE = 30            # SIMBAD types with fewer negatives are pooled as "other"
CENTER = 256             # center pixel of a 512 px parent patch

# Orientation of M31 for the deprojected radius
M31_RA, M31_DEC, M31_PA, M31_INC = 10.68473, 41.26904, 38.0, 77.0

VARS_PN = ["m5007", "a475", "a814", "color", "concentration", "sky475", "neighbors", "radius"]
VARS_NEG = ["a475", "a814", "color", "concentration", "sky475", "neighbors", "radius"]


def deprojected_radius(ra, dec):
    x = (np.asarray(ra, float) - M31_RA) * np.cos(np.radians(M31_DEC))
    y = np.asarray(dec, float) - M31_DEC
    pa = np.radians(M31_PA)
    xp = x * np.sin(pa) + y * np.cos(pa)
    yp = -x * np.cos(pa) + y * np.sin(pa)
    return np.hypot(xp, yp / np.cos(np.radians(M31_INC)))


def central_photometry(path):
    """Net flux of F814W and F475W within 3 px, sky level and concentration."""
    a = np.load(path, mmap_mode="r")
    k = np.asarray(a[:2, CENTER - 16:CENTER + 16, CENTER - 16:CENTER + 16], dtype=np.float64)
    yy, xx = np.mgrid[-16:16, -16:16] + 0.5
    r = np.hypot(yy, xx)
    ring = (r >= 8) & (r <= 15)
    out = {}
    for name, band in (("814", k[0]), ("475", k[1])):
        sky = float(np.median(band[ring]))
        net = band - sky
        out["f" + name] = float(net[r <= 3].sum())
        if name == "475":
            out["sky475"] = sky
            f2, f5 = float(net[r <= 2].sum()), float(net[r <= 5].sum())
            out["concentration"] = f2 / f5 if f5 > 0 else np.nan
    return out


def source_table(table, coords, master):
    """One row per source with the quantities to balance."""
    uv = (table[D.UV_FLAGS[0]] == 0) & (table[D.UV_FLAGS[1]] == 0)
    rows = []
    for (_, r), has_uv in zip(table.iterrows(), uv):
        d = {"source_id": r["source_id"], "class": r["class"], "part": int(r["part"]),
             "X": float(r["center_x"]), "Y": float(r["center_y"]),
             "neighbors": len(json.loads(r["neighbors"])), "uv": int(has_uv)}
        d.update(central_photometry(r["path"]))
        rows.append(d)
    T = pd.DataFrame(rows).set_index("source_id")
    for b in ("475", "814"):
        T["a" + b] = np.arcsinh(T["f" + b] / float(np.median(np.abs(T["f" + b]))))
    T["color"] = (T.f475 - T.f814) / (T.f475.abs() + T.f814.abs() + 1e-12)
    k = coords.drop_duplicates("Name").set_index("Name")
    T["radius"] = deprojected_radius(k["RA"].reindex(T.index), k["DEC"].reindex(T.index))
    typ = k["typ"].reindex(T.index).astype(str)
    count = typ[T["class"] == "Negative"].value_counts()
    T["type"] = np.where(T["class"] == "Positive", "PN",
                         np.where(typ.map(count).fillna(0) >= MIN_TYPE, typ, "other"))
    T["m5007"] = master.drop_duplicates("Name").set_index("Name")["m5007"].reindex(T.index)
    return T


def spatial_groups(T):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    g = pd.Series(index=T.index, dtype=object)
    for p, s in T.groupby("part"):
        xy = s[["X", "Y"]].to_numpy(float)
        pairs = cKDTree(xy).query_pairs(GROUP_DIST, p=np.inf, output_type="ndarray")
        n = len(s)
        A = (coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
             if len(pairs) else coo_matrix((n, n)))
        _, lab = connected_components(A, directed=False)
        g.loc[s.index] = ["P%d_%d" % (p, l) for l in lab]
    return g


def constraints(T):
    """(name, row mask, values): one balance constraint each, on all rows and on UV rows."""
    out = []
    pos = (T["class"] == "Positive").to_numpy()
    uv = T.uv.to_numpy() == 1
    for sub, m in (("all", np.ones(len(T), bool)), ("uv", uv)):
        for v in VARS_PN:
            x = T[v].to_numpy(float)
            out.append(("PN|%s|%s" % (v, sub), pos & m & np.isfinite(x), x))
        for v in VARS_NEG:
            x = T[v].to_numpy(float)
            out.append(("neg|%s|%s" % (v, sub), ~pos & m & np.isfinite(x), x))
        for t in sorted(set(T.type[~pos])):
            out.append(("type|%s|%s" % (t, sub), ~pos & m, (T.type.to_numpy() == t).astype(float)))
    return out


class Balance:
    """Group-level sums, so the cost of a move is updated in constant time."""

    def __init__(self, T, groups):
        self.gid, gi = np.unique(groups.reindex(T.index).to_numpy().astype(str), return_inverse=True)
        self.gi = gi
        G = len(self.gid)
        self.K = constraints(T)
        C = len(self.K)
        self.N, self.S, self.Q = np.zeros((G, C)), np.zeros((G, C)), np.zeros((G, C))
        for c, (_, m, x) in enumerate(self.K):
            xx = np.where(m, x, 0.0)
            self.N[:, c] = np.bincount(gi, weights=m.astype(float), minlength=G)
            self.S[:, c] = np.bincount(gi, weights=xx, minlength=G)
            self.Q[:, c] = np.bincount(gi, weights=xx * xx, minlength=G)
        pos = (T["class"] == "Positive").to_numpy().astype(float)
        uv = (T.uv.to_numpy() == 1).astype(float)
        self.P = np.stack([np.bincount(gi, minlength=G).astype(float),
                           np.bincount(gi, weights=pos, minlength=G),
                           np.bincount(gi, weights=uv, minlength=G)], axis=1)
        self.total = self.P.sum(0)

    def sums(self, a):
        A, B = np.zeros((3, 3, self.N.shape[1])), np.zeros((3, 3))
        for s in range(3):
            m = a == s
            A[s, 0], A[s, 1], A[s, 2] = self.N[m].sum(0), self.S[m].sum(0), self.Q[m].sum(0)
            B[s] = self.P[m].sum(0)
        return A, B

    @staticmethod
    def smd(A):
        n = np.maximum(A[:, 0], 1e-9)
        mu = A[:, 1] / n
        var = np.maximum(A[:, 2] / n - mu * mu, 0.0) * n / np.maximum(n - 1, 1)
        sd = np.sqrt((var[0] + var[1:]) / 2.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            d = (mu[1:] - mu[0]) / sd
        d[~np.isfinite(d)] = 0.0
        return d

    def cost(self, A, B):
        d = self.smd(A)
        share = B[:, 0] / self.total[0]
        pn = B[:, 1] / np.maximum(B[:, 0], 1)
        uv = B[:, 2] / np.maximum(B[:, 0], 1)
        pn0, uv0 = self.total[1] / self.total[0], self.total[2] / self.total[0]
        penalty = (((share - np.array([TARGET[p] for p in PARTS])) / TOL_SHARE) ** 2).sum() \
            + (((pn - pn0) / TOL_PN) ** 2).sum() + (((uv - uv0) / TOL_UV) ** 2).sum()
        return float((d ** 2).sum() + 0.1 * penalty)


def balanced_split(B, seed):
    """Move/swap search. Returns the part index (0 Train, 1 Val, 2 Test) of each group."""
    rng = np.random.default_rng(seed)
    G = len(B.gid)
    order = rng.permutation(G)
    cum = np.cumsum(B.P[order, 0]) / B.P[:, 0].sum()
    a = np.zeros(G, int)
    a[order[cum > TARGET["Train"]]] = 1
    a[order[cum > TARGET["Train"] + TARGET["Val"]]] = 2
    A, P = B.sums(a)
    j = B.cost(A, P)
    fails, steps, t0 = 0, 0, time.time()
    while fails < PATIENCE:
        steps += 1
        if rng.random() < 0.5:                                    # move one group
            g = rng.integers(G)
            s0 = a[g]
            s1 = (s0 + rng.integers(1, 3)) % 3
            dA, dP = np.stack([B.N[g], B.S[g], B.Q[g]]), B.P[g]
            A[s0] -= dA; A[s1] += dA; P[s0] -= dP; P[s1] += dP
            jj = B.cost(A, P)
            if jj < j:
                a[g], j, fails = s1, jj, 0
            else:
                A[s0] += dA; A[s1] -= dA; P[s0] += dP; P[s1] -= dP
                fails += 1
        else:                                                     # swap two groups
            g1, g2 = rng.integers(G), rng.integers(G)
            s1, s2 = a[g1], a[g2]
            if s1 == s2:
                fails += 1
                continue
            d1 = np.stack([B.N[g1], B.S[g1], B.Q[g1]])
            d2 = np.stack([B.N[g2], B.S[g2], B.Q[g2]])
            A[s1] += d2 - d1; A[s2] += d1 - d2
            P[s1] += B.P[g2] - B.P[g1]; P[s2] += B.P[g1] - B.P[g2]
            jj = B.cost(A, P)
            if jj < j:
                a[g1], a[g2], j, fails = s2, s1, jj, 0
            else:
                A[s1] -= d2 - d1; A[s2] -= d1 - d2
                P[s1] -= B.P[g2] - B.P[g1]; P[s2] -= B.P[g1] - B.P[g2]
                fails += 1
    print("  [seed %d] %d steps, cost %.4f, %.0f s" % (seed, steps, j, time.time() - t0))
    return a


def accepted(T, B, parts):
    """Check the acceptance criteria. Returns (passed, list of failures)."""
    from scipy.stats import chi2_contingency, ks_2samp
    a = pd.Series(parts).reindex(T.index).to_numpy()
    fails = []
    pn0, uv0 = (T["class"] == "Positive").mean(), T.uv.mean()
    for p in PARTS:
        m = a == p
        share, pn, uv = m.mean(), (T["class"][m] == "Positive").mean(), T.uv[m].mean()
        if not (abs(share - TARGET[p]) <= TOL_SHARE and abs(pn - pn0) <= TOL_PN
                and abs(uv - uv0) <= TOL_UV):
            fails.append(("share", p, round(share, 4), round(pn, 4), round(uv, 4)))
    for name, mask, x in B.K:
        if name.startswith("type|"):
            continue                       # types are checked with chi-square below
        for p in ("Val", "Test"):
            u, v = x[mask & (a == "Train")], x[mask & (a == p)]
            if len(u) < 5 or len(v) < 5:
                continue
            sd = np.sqrt((u.var(ddof=1) + v.var(ddof=1)) / 2.0)
            s = float((v.mean() - u.mean()) / sd) if sd > 0 else 0.0
            if abs(s) >= SMD_MAX:
                fails.append(("smd", name, p, round(s, 3)))
    pos, uvm = (T["class"] == "Positive").to_numpy(), T.uv.to_numpy() == 1
    x = T["m5007"].to_numpy(float)
    for sub, m in (("all", np.ones(len(T), bool)), ("uv", uvm)):
        for p in ("Val", "Test"):
            sel = pos & m & np.isfinite(x)
            u, v = x[sel & (a == "Train")], x[sel & (a == p)]
            if len(u) >= 5 and len(v) >= 5 and ks_2samp(u, v).pvalue <= KS_P:
                fails.append(("ks", sub, p))
    for p in ("Val", "Test"):
        m = ~pos & np.isin(a, ["Train", p])
        if chi2_contingency(pd.crosstab(T.type[m], a[m]).to_numpy())[1] <= CHI_P:
            fails.append(("chi2", p))
    return not fails, fails


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patch-root", default="data/patches")
    ap.add_argument("--coords", default="data/processed_coordinates.csv")
    ap.add_argument("--master", default="data/pn_master.csv")
    a = ap.parse_args()
    table = D.read_patch_table(a.patch_root)
    T = source_table(table, pd.read_csv(a.coords), pd.read_csv(a.master))
    T["group"] = spatial_groups(T)
    B = Balance(T, T["group"])
    print("[split] %d sources, %d groups, %d constraints" % (len(T), len(B.gid), len(B.K)))
    chosen = None
    for k in range(N_SEEDS):
        g = balanced_split(B, SEED + k)
        parts = pd.Series(np.array(PARTS)[g[B.gi]], index=T.index)
        ok, fails = accepted(T, B, parts)
        print("  [seed %d] accepted: %s%s" % (SEED + k, ok, "" if ok else " %s" % fails[:5]))
        if ok:
            chosen = parts
            break
    if chosen is None:
        raise SystemExit("no seed passed the acceptance criteria")
    out = table.drop(columns=["path"])
    out["group"] = out["source_id"].map(T["group"])
    out["split"] = out["source_id"].map(chosen)
    path = os.path.join(a.patch_root, "patches.csv")
    out.to_csv(path, index=False)
    print(out.groupby("split")["class"].value_counts().unstack().to_string())
    print("[+] split written to %s" % path)


if __name__ == "__main__":
    main()
