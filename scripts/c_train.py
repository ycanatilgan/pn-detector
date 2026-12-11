"""Stage c: train one ensemble member.

    python scripts/c_train.py --config configs/members/r50_3ch_percentile_c128.json \
        --patch-root data/patches --out runs/r50 [--all-data]

What one epoch does
-------------------
`samples_per_epoch` crops (16 000) are drawn from the parent patches with the
balanced sampler (65% from PN patches, `pndet.data.balanced_sampler`). Each
crop gets a random jitter inside a disk and a random element of D4 (rotation
and mirror), is stretched as set in the configuration, and goes to the model
in batches of 16. With the partial supervision rule, background is only
penalized in crops that contain a labeled negative (`pndet.model`).

Schedule: the learning rate rises linearly from 1/1000 of its value over the
first epoch (warm-up), then halves every 5 epochs (StepLR). Training runs
for the full 25 epochs; the weights of the last epoch are the result
(`last.pth`). A validation loss is computed after every epoch and the epoch
with the lowest one is also saved (`best.pth`). The released models are
the weights of the last epoch.

A batch whose loss is not finite is skipped and counted. If skipped batches
reach 1% of all planned batches, the run stops.

--all-data trains on every labeled patch (Train, Val and Test), as for the
released models. Without it, only the Train part is used.
"""
import argparse
import json
import math
import os
import random
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pndet import config as CFG  # noqa: E402
from pndet import data as D  # noqa: E402
from pndet import model as M  # noqa: E402

NONFINITE_LIMIT = 0.01


def seed_everything(seed):
    """One seed fixes model initialization, the sampler and the crop draws.

    cudnn autotuning can still pick different kernels between runs, so two
    runs agree in data order and initial weights, not bit for bit.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def to_device(images, targets, device):
    images = [im.to(device) for im in images]
    targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
    return images, targets


def train_one_epoch(model, optimizer, loader, device, epoch, warmup=None):
    model.train()
    total, used, skipped = 0.0, 0, 0
    for images, targets in tqdm(loader, desc="epoch %d" % epoch, leave=False):
        images, targets = to_device(images, targets, device)
        loss = sum(model(images, targets).values())
        if not torch.isfinite(loss):
            # Skip the step: a non-finite gradient would spoil every weight.
            skipped += 1
            if warmup is not None:
                warmup.step()      # the warm-up follows iterations, not steps
            continue
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if warmup is not None:
            warmup.step()
        total += loss.item()
        used += 1
    return (total / used if used else float("nan")), skipped


@torch.no_grad()
def validation_loss(model, loader, device):
    """Mean loss on the validation crops.

    torchvision detection models return losses only in training mode, so the
    model is put in training mode; batch-norm statistics are not updated
    (momentum 0). Batches with no usable anchor (non-finite loss) are left
    out of the mean.
    """
    model.train()
    momenta = {}
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            momenta[name], mod.momentum = mod.momentum, 0.0
    total, used = 0.0, 0
    for images, targets in loader:
        images, targets = to_device(images, targets, device)
        loss = sum(model(images, targets).values())
        if torch.isfinite(loss):
            total += loss.item()
            used += 1
    for name, mod in model.named_modules():
        if name in momenta:
            mod.momentum = momenta[name]
    return total / used if used else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--patch-root", default="data/patches")
    ap.add_argument("--out", required=True)
    ap.add_argument("--all-data", action="store_true",
                    help="train on Train, Val and Test (as for the released models)")
    ap.add_argument("--seed", type=int, default=None, help="override the seed of the config")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    cfg = CFG.load(a.config)
    if a.seed is not None:
        cfg["seed"] = a.seed
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    gen = seed_everything(int(cfg["seed"]))
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    table = D.read_patch_table(a.patch_root)
    train_rows, val_rows = D.training_sets(table, bool(cfg["uv_filter"]), a.all_data)
    train_set = D.PatchDataset(train_rows, cfg, mode="train")
    val_set = D.PatchDataset(val_rows, cfg, mode="val")
    sampler = D.balanced_sampler(train_rows, cfg, generator=gen)
    nw = a.workers
    train_loader = DataLoader(train_set, batch_size=int(cfg["batch_size"]), sampler=sampler,
                              generator=gen, num_workers=nw, pin_memory=True,
                              persistent_workers=nw > 0, collate_fn=D.collate)
    val_loader = DataLoader(val_set, batch_size=int(cfg["batch_size"]), shuffle=False,
                            num_workers=nw, pin_memory=True, persistent_workers=nw > 0,
                            collate_fn=D.collate)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = M.build_model(cfg, cfg["crop_size"]).to(device)
    optimizer = M.build_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=int(cfg["lr_step_size"]),
                                                gamma=float(cfg["lr_gamma"]))
    print("[train] %s on %s: %d training patches, %d validation patches"
          % (cfg["name"], device, len(train_set), len(val_set)))

    epochs = int(cfg["num_epochs"])
    limit = NONFINITE_LIMIT * epochs * len(train_loader)
    best, skipped_total, log = float("inf"), 0, []
    for epoch in range(1, epochs + 1):
        warmup = None
        if epoch == 1 and cfg["lr_warmup"]:
            # Same form as the torchvision detection reference recipe.
            warmup = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=1.0 / 1000, total_iters=min(1000, len(train_loader) - 1))
        train_loss, skipped = train_one_epoch(model, optimizer, train_loader, device, epoch, warmup)
        skipped_total += skipped
        if skipped_total >= limit:
            raise SystemExit("stopped: %d non-finite batches reach 1%% of the planned %d"
                             % (skipped_total, epochs * len(train_loader)))
        val_loss = validation_loss(model, val_loader, device)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        log.append({"epoch": epoch, "lr": lr, "train_loss": train_loss, "val_loss": val_loss,
                    "skipped_batches": skipped})
        print("epoch %2d  lr %.2e  train %.4f  val %.4f" % (epoch, lr, train_loss, val_loss))
        M.save_checkpoint(os.path.join(a.out, "last.pth"), model, cfg, {"epoch": epoch})
        if math.isfinite(val_loss) and val_loss < best:
            best = val_loss
            M.save_checkpoint(os.path.join(a.out, "best.pth"), model, cfg, {"epoch": epoch})
    pd.DataFrame(log).to_csv(os.path.join(a.out, "training_log.csv"), index=False)
    print("[+] done: %s (last.pth is the result)" % a.out)


if __name__ == "__main__":
    main()
