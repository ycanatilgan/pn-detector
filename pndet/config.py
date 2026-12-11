"""Member configuration files.

Every ensemble member is fully described by one JSON file in configs/members/.
The same file is used to train the member, to evaluate it and to run it on
the survey, and a copy is stored inside each checkpoint. Keys:

  name                     short name of the member
  backbone                 "resnet50_coco" or "swin_t_imagenet"
  input                    "3ch_mean" or "4band"            (stretch.py)
  stretch                  "percentile" or "asinh"          (stretch.py)
  p_low, p_high            percentiles of the percentile stretch
  asinh_f0, asinh_hi       scale of the asinh stretch
  crop_size                training crop side in pixels (64 or 128)
  jitter_radius            maximum shift of a training crop in pixels
  aug_group                dihedral augmentation group ("d4")
  box_radius               half side of the PN label box (7 -> 14 x 14 px)
  anchor_scale             anchor sizes are the torchvision defaults times this
  rpn_fg_iou_thresh        IoU at which an anchor counts as foreground
  ignore_iou_threshold     partial supervision rule (model.py)
  rpn_batch_size_per_image sampled anchors per image in the RPN loss
  box_batch_size_per_image sampled proposals per image in the box-head loss
  trainable_layers         number of backbone stages that are trained (of 5)
  optimizer                "sgd" or "adamw"
  lr, weight_decay         optimizer settings
  lr_step_size, lr_gamma   StepLR schedule (per epoch)
  lr_warmup                linear warm-up over the first epoch
  num_epochs, batch_size   training length and batch size (in crops)
  samples_per_epoch        crops drawn per epoch
  positive_fraction        share of crops drawn from PN patches
  seed                     random seed
  uv_filter                train only on patches with both UV bands
"""
import json

from . import stretch as S

REQUIRED = (
    "name", "backbone", "input", "stretch", "crop_size", "jitter_radius",
    "box_radius", "anchor_scale", "rpn_fg_iou_thresh", "ignore_iou_threshold",
    "rpn_batch_size_per_image", "box_batch_size_per_image", "trainable_layers",
    "optimizer", "lr", "lr_step_size", "lr_gamma", "lr_warmup", "num_epochs",
    "batch_size", "samples_per_epoch", "positive_fraction", "seed", "uv_filter",
)
BACKBONES = ("resnet50_coco", "swin_t_imagenet")


def check(cfg):
    """Stop with a clear message if a configuration is incomplete or inconsistent."""
    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise ValueError("member configuration %r misses keys: %s"
                         % (cfg.get("name"), missing))
    if cfg["backbone"] not in BACKBONES:
        raise ValueError("unknown backbone %r" % cfg["backbone"])
    if cfg["input"] not in S.INPUT_LAYOUTS:
        raise ValueError("unknown input %r" % cfg["input"])
    if cfg["stretch"] not in S.STRETCHES:
        raise ValueError("unknown stretch %r" % cfg["stretch"])
    if cfg["input"] in S.UV_LAYOUTS and not cfg["uv_filter"]:
        # Models that read UV are only trained and run where both UV bands exist.
        raise ValueError("input %r reads the UV bands, so uv_filter must be true"
                         % cfg["input"])
    if cfg["backbone"] == "resnet50_coco" and S.N_CHANNELS[cfg["input"]] != 3:
        raise ValueError("the ResNet-50 member is defined for the 3-channel input only")
    return cfg


def load(path):
    with open(path, encoding="utf-8") as f:
        return check(json.load(f))


def uses_uv(cfg):
    return cfg["input"] in S.UV_LAYOUTS
