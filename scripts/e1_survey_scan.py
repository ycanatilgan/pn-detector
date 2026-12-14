"""Stage e1: run all members over the mosaics and write their raw detections.

    python scripts/e1_survey_scan.py --checkpoints weights/r50_3ch_percentile_c128.pth \
        weights/swint_4band_percentile_c128.pth weights/swint_4band_asinh_c128.pth \
        weights/swint_4band_percentile_c64.pth --mosaic-dir /path/to/mosaics --out survey/

The checkpoints given are the members of one ensemble (see README.md for the
two released ensembles).

Windows
-------
Each field is covered by 512 x 512 windows with a step of 384 pixels, so
neighboring windows overlap by 128 pixels. The last window of a row or
column is moved back to end at the mosaic edge, so no strip is left out.

Each window "owns" the part of the sky that is closer to its center than to
the center of any neighbor (the mid-lines between window centers). A
detection is kept only from the window that owns its position. Every point
is therefore judged by exactly one window, at least 64 pixels from that
window's edge (except at the mosaic border).

Windows with less than 10% nonzero F814W pixels lie outside the footprint
and are skipped. All members see the same 4-band window; each member
derives its own input and stretch from it (`pndet.stretch.prepare_input`).
Members that read UV run only on windows where both UV bands have data;
members without UV input run everywhere.

Detections with a score below 0.5 are dropped. Within a member, detections
that overlap across windows are merged by non-maximum suppression at IoU 0.3.
Nothing is merged between members here; that is the next stage.

Outputs per field: part{N}_raw.csv.gz (member, x0, y0, x1, y1, score in
mosaic pixels) and part{N}_uv.csv.gz (window corner and UV flag), plus
scan_settings.json.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torchvision
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pndet import config as CFG  # noqa: E402
from pndet import model as M  # noqa: E402
from pndet import stretch as S  # noqa: E402
from pndet import uv as UV  # noqa: E402
from pndet.mosaics import PARTS, WindowCutter, mosaic_dir  # noqa: E402

WINDOW = 512
EDGE_MARGIN = 64             # step = WINDOW - 2 * EDGE_MARGIN = 384
DARK_FRACTION = 0.10
SCORE_FLOOR = 0.5
NMS_IOU = 0.3


def window_starts(length, window, step):
    """Window corners along one axis; the last window ends at the edge."""
    if length < window:
        return [0]
    s = list(range(0, length - window + 1, step))
    if s[-1] != length - window:
        s.append(length - window)
    return s


def ownership(starts, window):
    """Owned interval [lo, hi) of each window: between mid-lines of neighboring centers."""
    c = np.asarray(starts, float) + window / 2.0
    mid = (c[1:] + c[:-1]) / 2.0
    lo, hi = np.r_[-np.inf, mid], np.r_[mid, np.inf]
    return {int(s): (l, h) for s, l, h in zip(starts, lo, hi)}


def scan_part(part, members, cutter, device, step, batch):
    if cutter.shape(part) is None:
        print("[-] Part %d: mosaics not found" % part)
        return None
    h, w = cutter.shape(part)
    ys, xs = window_starts(h, WINDOW, step), window_starts(w, WINDOW, step)
    own_x, own_y = ownership(xs, WINDOW), ownership(ys, WINDOW)
    found = {m["name"]: {"box": [], "score": []} for m in members}
    uv_map, stack, corners, has_uv = [], [], [], []

    def flush():
        if not stack:
            return
        arr = np.stack(stack)
        uvf = np.array(has_uv, bool)
        for m in members:
            sel = np.flatnonzero(uvf) if m["uv"] else np.arange(len(arr))
            if not len(sel):
                continue
            x = torch.from_numpy(np.stack([S.prepare_input(arr[i], m["cfg"]) for i in sel]))
            with torch.no_grad():
                out = m["model"](x.to(device))
            for i, o in zip(sel, out):
                keep = (o["scores"] >= SCORE_FLOOR) & (o["labels"] == 1)
                if not keep.any():
                    continue
                b = o["boxes"][keep].cpu().clone()
                s = o["scores"][keep].cpu().clone()
                ox, oy = corners[i]
                b[:, [0, 2]] += ox
                b[:, [1, 3]] += oy
                (xl, xh), (yl, yh) = own_x[ox], own_y[oy]
                mx, my = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
                inside = (mx >= xl) & (mx < xh) & (my >= yl) & (my < yh)
                if inside.any():
                    found[m["name"]]["box"].append(b[inside])
                    found[m["name"]]["score"].append(s[inside])
        stack.clear()
        corners.clear()
        has_uv.clear()

    t0 = time.time()
    for y0 in tqdm(ys, desc="Part %d rows" % part):
        for x0 in xs:
            opt = cutter.optical(part, x0 + WINDOW // 2, y0 + WINDOW // 2)
            if opt is None or np.count_nonzero(opt["f814"]) < WINDOW * WINDOW * DARK_FRACTION:
                continue
            got = cutter.add_uv(opt)        # the UV look-up is the slow part, so only here
            uv_map.append((x0, y0, int(got["uv"])))
            stack.append(got["array"])
            corners.append((x0, y0))
            has_uv.append(got["uv"])
            if len(stack) >= batch:
                flush()
    flush()
    print("[+] Part %d: %d windows in %.1f min" % (part, len(uv_map), (time.time() - t0) / 60))

    tables = []
    for m in members:
        f = found[m["name"]]
        if not f["box"]:
            continue
        b, s = torch.cat(f["box"]), torch.cat(f["score"])
        keep = torchvision.ops.nms(b, s, NMS_IOU)
        d = pd.DataFrame(b[keep].numpy(), columns=["x0", "y0", "x1", "y1"])
        d.insert(0, "member", m["name"])
        d.insert(0, "part", part)
        d["score"] = s[keep].numpy()
        d["uv_member"] = int(m["uv"])
        tables.append(d)
    raw = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(
        columns=["part", "member", "x0", "y0", "x1", "y1", "score", "uv_member"])
    uvt = pd.DataFrame(uv_map, columns=["x0", "y0", "uv"])
    uvt.insert(0, "part", part)
    return raw, uvt


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--mosaic-dir", default=None)
    ap.add_argument("--uv-index", default="data/uv_visit_index.json")
    ap.add_argument("--uv-shifts", default=None, help="optional per-visit shift table (JSON)")
    ap.add_argument("--parts", nargs="+", type=int, default=list(PARTS))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    members = []
    for path in a.checkpoints:
        model, cfg = M.load_member(path, device, WINDOW)
        members.append({"name": cfg["name"], "model": model, "cfg": cfg, "uv": CFG.uses_uv(cfg)})
        print("[member] %s (UV: %s)" % (cfg["name"], CFG.uses_uv(cfg)))
    step = WINDOW - 2 * EDGE_MARGIN
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "scan_settings.json"), "w", encoding="utf-8") as f:
        json.dump({"members": [m["name"] for m in members], "window": WINDOW, "step": step,
                   "edge_margin": EDGE_MARGIN, "score_floor": SCORE_FLOOR, "nms_iou": NMS_IOU,
                   "dark_fraction": DARK_FRACTION}, f, indent=2)
    cutter = WindowCutter(mosaic_dir(a.mosaic_dir), WINDOW, UV.load_index(a.uv_index),
                          UV.load_shifts(a.uv_shifts))
    for p in a.parts:
        res = scan_part(p, members, cutter, device, step, a.batch)
        if res is None:
            raise SystemExit("Part %d could not be scanned" % p)
        raw, uvt = res
        raw.to_csv(os.path.join(a.out, "part%d_raw.csv.gz" % p), index=False)
        uvt.to_csv(os.path.join(a.out, "part%d_uv.csv.gz" % p), index=False)
        print("[+] Part %d: %d detections" % (p, len(raw)))
    cutter.close()


if __name__ == "__main__":
    main()
