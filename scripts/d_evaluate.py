"""Stage d: purity P@L of one member on the validation or test windows.

    python scripts/d_evaluate.py --checkpoint weights/r50_3ch_percentile_c128.pth \
        --patch-root data/patches --mosaic-dir /path/to/mosaics --split Test --out eval/r50

Evaluation windows are the whole 512 x 512 parent patches of the chosen part
of the split, restricted to patches with both UV bands so that all members
are scored on the same windows. Each window is shown to the model once,
without jitter or rotation, after the member's own stretch. The detections
of class PN (torchvision default post-processing: score above 0.05, NMS at
IoU 0.5 within the window, at most 100 per window) are then reduced to
distinct sky objects and scored as described in `pndet/metrics.py`.

Outputs in --out:
  predictions.csv.gz   window, x0, y0, x1, y1, score    (window pixels)
  truth.csv.gz         window, x0, y0, x1, y1, kind     (pos = PN, neg = labeled negative)
  purity.csv           P@L table for L = 20, 50, 100, 200, 300
  summary.json         P@200, ceiling, number of distinct known PNe

The released checkpoints were trained on all labeled data, including Val
and Test. The validation and test numbers of the paper are for members
trained on the Train part only (c_train.py without --all-data).
"""
import argparse
import json
import os
import sys

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pndet import config as CFG  # noqa: E402
from pndet import data as D  # noqa: E402
from pndet import metrics as MET  # noqa: E402
from pndet import model as M  # noqa: E402
from pndet.mosaics import mosaic_dir  # noqa: E402
from pndet.sky import SkyFrame  # noqa: E402

WINDOW = 512


@torch.no_grad()
def run(model, loader, device):
    preds, truth = [], []
    i = 0
    for images, targets in tqdm(loader, desc="windows"):
        out = model([im.to(device) for im in images])
        for o, t in zip(out, targets):
            keep = o["labels"].cpu() == 1          # PN class only
            for b, s in zip(o["boxes"].cpu()[keep].tolist(), o["scores"].cpu()[keep].tolist()):
                preds.append((i, *b, s))
            for kind, key in (("pos", "boxes"), ("neg", "neg_boxes")):
                for b in t[key].tolist():
                    truth.append((i, *b, kind))
            i += 1
    return (pd.DataFrame(preds, columns=["window", "x0", "y0", "x1", "y1", "score"]),
            pd.DataFrame(truth, columns=["window", "x0", "y0", "x1", "y1", "kind"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--patch-root", default="data/patches")
    ap.add_argument("--mosaic-dir", default=None, help="for the WCS of the fields")
    ap.add_argument("--split", default="Test", choices=D.SPLITS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    # Deterministic kernels: the same checkpoint gives the same scores.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = M.load_member(a.checkpoint, device, WINDOW)
    CFG.check(cfg)

    table = D.read_patch_table(a.patch_root)
    rows = D.select_split(table, a.split, uv_filter=True)
    ds = D.PatchDataset(rows, cfg, mode="eval", crop_size=WINDOW)
    loader = DataLoader(ds, batch_size=a.batch, shuffle=False, num_workers=a.workers,
                        collate_fn=D.collate)
    preds, truth = run(model, loader, device)

    origins = [ds.crop_origin(i) for i in range(len(ds))]
    frame = SkyFrame(mosaic_dir(a.mosaic_dir), sorted({o[0] for o in origins}))
    table_pl, summary = MET.purity_table(preds, truth, origins, frame)
    summary.update({"member": cfg["name"], "split": a.split, "windows": len(ds),
                    "checkpoint": os.path.basename(a.checkpoint)})

    os.makedirs(a.out, exist_ok=True)
    preds.to_csv(os.path.join(a.out, "predictions.csv.gz"), index=False)
    truth.to_csv(os.path.join(a.out, "truth.csv.gz"), index=False)
    table_pl.to_csv(os.path.join(a.out, "purity.csv"), index=False)
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(table_pl.to_string(index=False))
    print("[+] P@200 = %.3f (ceiling %.3f, %d distinct known PNe)"
          % (summary["P@200"], summary["ceiling@200"], summary["distinct_known_pne"]))


if __name__ == "__main__":
    main()
