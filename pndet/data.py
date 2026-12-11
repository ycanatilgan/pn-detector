"""Parent-patch dataset, data split and balanced sampling.

Patch table
-----------
Stage b writes one row per labeled source to <patch_root>/patches.csv:

  file          path of the .npy parent patch, relative to <patch_root>
  source_id     SIMBAD main identifier (or catalog name)
  class         "Positive" (PN) or "Negative" (labeled non-PN)
  part          field (1-4)
  center_x/y    mosaic pixel of the patch center (the source position)
  parent_size   side of the parent patch (512)
  neighbors     JSON list [[x, y, label], ...] of all labeled sources whose
                box reaches into the parent, in parent pixels
                (label 1 = PN, 0 = negative)
  uv_f336_missing, uv_f275_missing
                1 if no UV visit of that band covers the patch
  group, split  spatial group and part of the split (added by stage b3)

Split
-----
The split is spatial: sources closer than 270 pixels (13.5") in a field form
one group, and a whole group goes to one part (Train, Val or Test). This
keeps a source, its neighbors and any crop around them out of two parts at
once. Stage b3 builds the split once and writes it into the patch table;
training and evaluation only read it.

With `--all-data` (c_train.py) every row is used for training, as for the
released models; the validation rows then still give a validation loss.
"""
import json
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from . import geometry as G
from . import stretch as S

UV_FLAGS = ("uv_f336_missing", "uv_f275_missing")
SPLITS = ("Train", "Val", "Test")


def read_patch_table(patch_root):
    path = os.path.join(patch_root, "patches.csv")
    if not os.path.exists(path):
        raise SystemExit("Patch table not found: %s (run stage b2 first)" % path)
    df = pd.read_csv(path)
    df["path"] = [os.path.join(patch_root, f) for f in df["file"]]
    return df


def uv_covered(df, where=""):
    """Rows where both UV bands have real data."""
    missing = [c for c in UV_FLAGS if c not in df.columns]
    if missing:
        raise ValueError("UV filter requested (%s) but the patch table has no %s" % (where, missing))
    keep = (df[UV_FLAGS[0]].astype(int) == 0) & (df[UV_FLAGS[1]].astype(int) == 0)
    print("[uv filter %s] %d -> %d patches" % (where, len(df), int(keep.sum())))
    if not keep.any():
        raise ValueError("UV filter removed every patch (%s)" % where)
    return df[keep]


def select_split(df, part, uv_filter):
    """Rows of one part of the split, optionally restricted to UV coverage."""
    if "split" not in df.columns:
        raise SystemExit("The patch table has no 'split' column; run stage b3 first.")
    out = df[df["split"] == part]
    return uv_covered(out, part) if uv_filter else out


def training_sets(df, uv_filter, all_data=False):
    """(training rows, validation rows) for c_train.py.

    all_data=False : Train for training, Val for the validation loss.
    all_data=True  : every row for training (as for the released models);
                     Val also gives a validation loss.
    """
    train = df if all_data else df[df["split"] == "Train"]
    val = df[df["split"] == "Val"]
    if uv_filter:
        train = uv_covered(train, "train")
        val = uv_covered(val, "val")
    return train, val


class PatchDataset(Dataset):
    """Crops from parent patches, cut when an item is requested.

    mode="train" : random jitter and random dihedral transform per request,
                   so a source looks different in every epoch.
    mode="val"   : the same kind of jitter and transform, but drawn from a
                   generator seeded with (seed + index), so every epoch sees
                   the same validation crops and the validation loss can be
                   compared between epochs.
    mode="eval"  : no jitter and no transform. With crop_size equal to the
                   parent size this returns the whole parent, which is how
                   evaluation windows are built.

    The member configuration is copied into the instance, so DataLoader
    workers in separate processes use the same stretch and input layout as
    the main process.
    """

    def __init__(self, rows, cfg, mode="train", crop_size=None, seed=1234):
        if mode not in ("train", "val", "eval"):
            raise ValueError("mode must be train, val or eval, got %r" % mode)
        self.df = rows.reset_index(drop=True)
        self.mode = mode
        self.crop_size = int(crop_size or cfg["crop_size"])
        self.box_radius = int(cfg["box_radius"])
        self.layout = cfg["input"]
        self.stretch_cfg = {k: cfg.get(k) for k in
                            ("stretch", "p_low", "p_high", "asinh_f0", "asinh_hi")}
        self.group = G.AUG_GROUPS[cfg.get("aug_group", "d4")]
        self.jitter = int(cfg["jitter_radius"]) if mode != "eval" else 0
        self.seed = seed
        self._rng = None
        parent = int(self.df["parent_size"].min())
        if self.jitter > (parent - self.crop_size) // 2:
            raise ValueError("jitter %d does not fit: parent %d, crop %d"
                             % (self.jitter, parent, self.crop_size))
        if self.layout in S.UV_LAYOUTS and all(c in self.df for c in UV_FLAGS):
            bad = int(((self.df[UV_FLAGS[0]] != 0) | (self.df[UV_FLAGS[1]] != 0)).sum())
            if bad:
                raise ValueError("input %r reads UV but %d patches have no UV data"
                                 % (self.layout, bad))

    def _train_rng(self):
        # Seeded from torch.initial_seed(), which differs per worker and per
        # epoch but follows from the seed of the run: no two workers draw the
        # same crops, and a run can be repeated.
        if self._rng is None:
            self._rng = np.random.default_rng(torch.initial_seed() % (2 ** 32))
        return self._rng

    def _transform(self, idx):
        """(sx, sy, k, flip) for one item, following `mode`."""
        if self.mode == "eval":
            return 0, 0, 0, False
        rng = self._train_rng() if self.mode == "train" else np.random.default_rng(self.seed + idx)
        sx, sy = G.sample_jitter(rng, self.jitter)
        k, flip = self.group[int(rng.integers(0, len(self.group)))]
        return sx, sy, k, flip

    def __len__(self):
        return len(self.df)

    def crop_origin(self, idx):
        """Mosaic pixel of the crop's (0, 0) for evaluation items (no jitter)."""
        row = self.df.iloc[idx]
        par = int(row["parent_size"])
        x0, y0 = G.crop_origin(par, self.crop_size, 0, 0)
        return (int(row["part"]),
                int(row["center_x"]) - par // 2 + x0,
                int(row["center_y"]) - par // 2 + y0)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        parent = np.load(row["path"])
        par = int(row["parent_size"])
        if parent.shape != (4, par, par) or parent.dtype != np.float32:
            raise ValueError("bad parent patch %s: %s %s" % (row["path"], parent.shape, parent.dtype))
        ps = self.crop_size
        sx, sy, k, flip = self._transform(idx)
        x0, y0 = G.crop_origin(par, ps, sx, sy)
        crop = S.derive_input(parent[:, y0:y0 + ps, x0:x0 + ps], self.layout)
        img = np.stack([G.dihedral_image(c, k, flip) for c in crop])
        img = S.apply_stretch(img, self.stretch_cfg)
        img = torch.tensor(np.ascontiguousarray(img), dtype=torch.float32)

        boxes, labels = G.boxes_from_neighbors(json.loads(row["neighbors"]), sx, sy, k, flip,
                                               ps, self.box_radius, par)
        pn, neg = [], []
        for (x1, y1, x2, y2), lab in zip(boxes, labels):
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(ps, x2), min(ps, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            (pn if lab == 1 else neg).append([x1, y1, x2, y2])
        target = {
            "boxes": torch.tensor(pn, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.ones((len(pn),), dtype=torch.int64),
            # Labeled non-PN boxes. They are not detection targets; the
            # partial supervision rule (model.py) uses them to decide where
            # background is supervised.
            "neg_boxes": torch.tensor(neg, dtype=torch.float32).reshape(-1, 4),
            "image_id": torch.tensor([idx]),
        }
        return img, target


def collate(batch):
    return tuple(zip(*batch))


def balanced_sampler(rows, cfg, generator=None):
    """Draw crops so that `positive_fraction` of them come from PN patches.

    Each patch is drawn at random with replacement. PN patches get the weight
    f / n_pos and negative patches (1 - f) / n_neg, so the share of PN crops
    is f regardless of how many patches of each kind exist (635 PN patches
    against about 7900 negatives). One epoch is `samples_per_epoch` draws.
    """
    f = float(cfg["positive_fraction"])
    is_pos = (rows["class"] == "Positive").to_numpy()
    n_pos, n_neg = int(is_pos.sum()), int((~is_pos).sum())
    w = np.where(is_pos, f / n_pos, (1.0 - f) / n_neg)
    n = int(cfg["samples_per_epoch"])
    print("[sampler] %d PN / %d negative patches, %d crops per epoch, PN share %.2f"
          % (n_pos, n_neg, n, f))
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=n,
                                 replacement=True, generator=generator)
