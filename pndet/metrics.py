"""Purity of a ranked list: P@L over distinct sky objects.

Definition
----------
A trained model is run on every evaluation window (the 512 x 512 parent
patches of the validation or test part that have UV coverage). Each
detection is a box with a score. Because windows around nearby sources
overlap, the same sky object can be detected in more than one window, so
the detections are first reduced to distinct objects:

  1. Known PNe: all PN label boxes of the windows are placed on the sky and
     merged within 0.75" (15 pixels). The result is the list U of distinct
     known PNe. Labeled negatives are merged in the same way.
  2. Detections are visited in order of decreasing score. A detection within
     0.75" of an already kept detection is a duplicate and is skipped. The
     first L kept detections form the list of length L.
  3. A kept detection is a true positive if a not yet claimed PN of U lies
     within 0.75"; the nearest such PN is then claimed, so each PN counts
     once. Otherwise it is a contaminant if a labeled negative lies within
     0.75", and an unknown object if not.

P@L = (true positives among the first L) / L. The main measure is P@200.
Because most objects in the windows have no label, and some of them are
unknown PNe, P@L is a lower limit on the real purity. A perfect ranking of
the known PNe gives P@L = |U| / L when |U| < L (the "ceiling"); the share of
the ceiling a model reaches equals the fraction of the known PNe it places
in the list.
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .sky import chord

MATCH_ARCSEC = 0.75                       # 15 pixels at 0.05" per pixel
REPORT_LENGTHS = (20, 50, 100, 200, 300)
MAIN_LENGTH = 200


def greedy_merge(v, r):
    """Visit vectors in order; keep one, drop everything within r of it.

    Returns the indices of the kept vectors. The input order decides which
    member of a group survives (for detections: the highest score).
    """
    if not len(v):
        return np.zeros(0, int)
    tree, taken = cKDTree(v), np.zeros(len(v), bool)
    keep = []
    for i in range(len(v)):
        if taken[i]:
            continue
        keep.append(i)
        taken[tree.query_ball_point(v[i], r)] = True
    return np.array(keep, int)


def box_vectors(df, origins, frame):
    """Sky vectors of box centers. `origins[i]` = (part, x0, y0) of window i."""
    part = np.array([origins[i][0] for i in df.window.to_numpy(int)])
    ox = np.array([origins[i][1] for i in df.window.to_numpy(int)], float)
    oy = np.array([origins[i][2] for i in df.window.to_numpy(int)], float)
    cx = (df.x0.to_numpy() + df.x1.to_numpy()) / 2
    cy = (df.y0.to_numpy() + df.y1.to_numpy()) / 2
    return frame.unit_vectors(part, ox + cx, oy + cy)


def purity_table(preds, truth, origins, frame, lengths=REPORT_LENGTHS):
    """P@L for each list length L.

    preds  : DataFrame window, x0, y0, x1, y1, score   (window pixels)
    truth  : DataFrame window, x0, y0, x1, y1, kind    (kind "pos" or "neg")
    Returns (table, summary).
    """
    r = chord(MATCH_ARCSEC)
    U = box_vectors(truth[truth.kind == "pos"], origins, frame)
    U = U[greedy_merge(U, r)]
    N = box_vectors(truth[truth.kind == "neg"], origins, frame)
    N = N[greedy_merge(N, r)]

    preds = preds.sort_values("score", ascending=False, kind="mergesort")
    lmax = max(lengths)
    # Only the top of the score list can enter the first lmax distinct
    # objects; start with a deep slice and widen it if needed.
    depth = min(len(preds), 20 * lmax)
    while True:
        q = preds.head(depth)
        v = box_vectors(q, origins, frame)
        kept = greedy_merge(v, r)
        if len(kept) >= lmax or depth >= len(preds):
            break
        depth = min(len(preds), depth * 4)
    kept = kept[:lmax]
    vk, sc = v[kept], q.score.to_numpy()[kept]

    is_tp, is_neg = np.zeros(len(kept), bool), np.zeros(len(kept), bool)
    claimed = np.zeros(len(U), bool)
    tu = cKDTree(U) if len(U) else None
    tn = cKDTree(N) if len(N) else None
    for j in range(len(kept)):
        if tu is not None:
            free = [u for u in tu.query_ball_point(vk[j], r) if not claimed[u]]
            if free:
                u = min(free, key=lambda k: float(np.sum((U[k] - vk[j]) ** 2)))
                claimed[u] = is_tp[j] = True
                continue
        if tn is not None and tn.query_ball_point(vk[j], r):
            is_neg[j] = True

    rows = []
    for L in lengths:
        n = min(L, len(kept))
        tp, cn = int(is_tp[:n].sum()), int(is_neg[:n].sum())
        rows.append({"L": L, "returned": n, "true_positives": tp,
                     "P@L": tp / L, "ceiling": min(len(U), L) / L,
                     "share_of_ceiling": tp / min(len(U), L) if len(U) else np.nan,
                     "labeled_negatives": cn, "unknown": n - tp - cn,
                     "min_score": float(sc[n - 1]) if n else np.nan})
    table = pd.DataFrame(rows)
    main = table[table.L == MAIN_LENGTH].iloc[0]
    summary = {"P@200": float(main["P@L"]), "ceiling@200": float(main["ceiling"]),
               "share_of_ceiling@200": float(main["share_of_ceiling"]),
               "distinct_known_pne": int(len(U)), "distinct_labeled_negatives": int(len(N)),
               "detections": int(len(preds)), "match_arcsec": MATCH_ARCSEC}
    return table, summary
