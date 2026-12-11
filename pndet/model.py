"""Faster R-CNN members: construction, small anchors and partial supervision.

Two backbones are used:

  resnet50_coco    torchvision Faster R-CNN ResNet-50-FPN with COCO weights.
                   COCO pre-trains the backbone, the feature pyramid (FPN) and
                   the box head. Only the last classification layer is new.
  swin_t_imagenet  Swin-T with ImageNet-1k weights, followed by a new FPN, a new
                   region proposal network (RPN) and a new box head.

Both are adapted in the same four steps:

  1. Input channels. The Swin-T members read four bands. Their first layer
     (patch embedding) is widened: the weights of the fourth channel are the
     mean of the three pre-trained channels, and all weights are multiplied
     by 0.85 so that the response of the first stage stays close to its
     pre-trained level. The normalization constants of the input transform
     get a fourth value (the mean of the three).
  2. Anchors. The torchvision anchors (32 to 512 pixels, three aspect ratios)
     are much larger than a PN label box (14 x 14 pixels). They are scaled by
     0.5 (16 to 256 pixels) and made square, because a PN is a point source.
     The RPN head is rebuilt for one anchor per location, and an anchor counts
     as foreground from IoU 0.5 (torchvision: 0.7).
  3. Partial supervision (see `apply_partial_supervision`).
  4. Loss sampling budgets per image (`rpn_batch_size_per_image`,
     `box_batch_size_per_image`).

New layers draw their initial weights from the global random generator, so
the order of these steps matters for reproduction from a seed.
"""
import types
from collections import OrderedDict

import numpy as np
import torch
import torchvision
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import (FastRCNNPredictor,
                                                      fasterrcnn_resnet50_fpn)
from torchvision.models.detection.rpn import RPNHead

from . import stretch as S

# Scale of the widened first layer for 4-band input (step 1 above).
FOUR_CHANNEL_SCALE = 0.850


# ----------------------------------------------------------------- backbones
class SwinFPNBackbone(torch.nn.Module):
    """Swin-T feature extractor with an FPN, in the torchvision BackboneWithFPN form.

    torchvision `swin_t().features` has eight blocks: [0] patch embedding
    (stride 4), [1] stage 1, [2] merging, [3] stage 2, [4] merging,
    [5] stage 3, [6] merging, [7] stage 4. The outputs of the four stages
    (stride 4/8/16/32, 96/192/384/768 channels, NHWC layout) each get a
    LayerNorm, are turned to NCHW and go into the FPN. The FPN with an extra
    max-pool level gives the same five levels as ResNet-50-FPN (P2 to P6), so
    the same anchors work for both backbones and a 14 pixel box falls on P2.

    Freezing (`trainable_layers`): the eight blocks form five groups,
    [patch embedding], [stage 1], [merging + stage 2], [merging + stage 3],
    [merging + stage 4]. The last `trainable_layers` groups are trained;
    with 3, the patch embedding and stage 1 stay frozen, as conv1 and layer1
    do in ResNet-50. The new LayerNorms and the FPN are always trained.
    """

    def __init__(self, trainable_layers):
        super().__init__()
        from torchvision.models import Swin_T_Weights, swin_t
        from torchvision.ops.feature_pyramid_network import (FeaturePyramidNetwork,
                                                             LastLevelMaxPool)
        channels = (96, 192, 384, 768)
        net = swin_t(weights=Swin_T_Weights.IMAGENET1K_V1)
        self.body = net.features
        self.outputs = (1, 3, 5, 7)
        # The last stage reuses the pre-trained final norm of Swin-T.
        self.norms = torch.nn.ModuleList(
            [torch.nn.LayerNorm(c) for c in channels[:-1]] + [net.norm])
        self.fpn = FeaturePyramidNetwork(list(channels), 256, extra_blocks=LastLevelMaxPool())
        self.out_channels = 256
        tl = int(trainable_layers)
        if not 0 <= tl <= 5:
            raise ValueError("trainable_layers must be 0-5, got %r" % tl)
        groups = [[0], [1], [2, 3], [4, 5], [6, 7]]
        trained = {i for g in groups[5 - tl:] for i in g} if tl else set()
        for i, block in enumerate(self.body):
            for p in block.parameters():
                p.requires_grad_(i in trained)

    def forward(self, x):
        feats = OrderedDict()
        j = 0
        for i, block in enumerate(self.body):
            x = block(x)
            if i in self.outputs:
                y = self.norms[j](x)
                feats[str(j)] = y.permute(0, 3, 1, 2).contiguous()
                j += 1
        return self.fpn(feats)


def _widen_swin_input(model, n_channels):
    """Step 1: widen the Swin-T patch embedding from 3 to 4 input channels."""
    if n_channels == 3:
        return model
    if n_channels != 4:
        raise ValueError("Swin-T members take 3 or 4 channels, got %d" % n_channels)
    pe = model.backbone.body[0][0]
    with torch.no_grad():
        w = pe.weight.data
        new_w = torch.cat([w, w.mean(dim=1, keepdim=True)], dim=1).clone() * FOUR_CHANNEL_SCALE
    new = torch.nn.Conv2d(4, pe.out_channels, kernel_size=pe.kernel_size,
                          stride=pe.stride, padding=pe.padding, bias=(pe.bias is not None))
    new.weight.data = new_w
    if pe.bias is not None:
        new.bias.data = pe.bias.data.clone()
    # A fresh Conv2d is trainable by default. Keep the frozen state of the
    # layer it replaces, otherwise `trainable_layers` would mean something
    # different for 3- and 4-channel models.
    for p_new, p_old in ((new.weight, pe.weight), (new.bias, pe.bias)):
        if p_new is not None and p_old is not None:
            p_new.requires_grad_(bool(p_old.requires_grad))
    model.backbone.body[0][0] = new
    tr = model.transform
    tr.image_mean = list(tr.image_mean) + [float(np.mean(tr.image_mean))]
    tr.image_std = list(tr.image_std) + [float(np.mean(tr.image_std))]
    return model


# ------------------------------------------------------------------- anchors
def apply_small_anchors(model, cfg):
    """Step 2: square anchors scaled to the size of a PN box, new RPN head."""
    scale = float(cfg["anchor_scale"])
    old = model.rpn.anchor_generator
    sizes = tuple(tuple(max(4, int(round(s * scale))) for s in lvl) for lvl in old.sizes)
    ratios = ((1.0,),) * len(sizes)
    model.rpn.anchor_generator = AnchorGenerator(sizes=sizes, aspect_ratios=ratios)
    n_anchors = model.rpn.anchor_generator.num_anchors_per_location()[0]
    model.rpn.head = RPNHead(model.rpn.head.cls_logits.in_channels, n_anchors)
    model.rpn.proposal_matcher.high_threshold = float(cfg["rpn_fg_iou_thresh"])
    return model


# -------------------------------------------------------- partial supervision
def apply_partial_supervision(model, cfg):
    """Step 3: penalize background only near labeled non-PN sources.

    Most objects in a crop have no label: they may be stars, clusters or PNe
    that no survey has found. Standard Faster R-CNN treats every anchor and
    proposal that does not match a PN box as background, which would teach
    the model to suppress the unknown PNe as well.

    The rule: an anchor (in the RPN) or a proposal (in the box head) that
    would be background is kept as background only if its IoU with a
    labeled negative box is at or above `ignore_iou_threshold`. All other
    background anchors and proposals get the label -1 and are left out of
    the loss. A crop without any labeled negative therefore contributes no
    background loss at all.

    With the threshold at zero (all members), the rule acts at the level
    of the crop: in a crop that contains a labeled negative, all background
    is supervised; in a crop without one, none is. PN boxes are always
    supervised as foreground.
    """
    thr = float(cfg["ignore_iou_threshold"])
    default_rpn_assign = model.rpn.assign_targets_to_anchors

    def rpn_assign(self, anchors, targets):
        labels, matched = default_rpn_assign(anchors, targets)
        for i, target in enumerate(targets):
            neg = target.get("neg_boxes", torch.empty((0, 4), device=anchors[i].device))
            bg = labels[i] == 0.0
            if not bg.any():
                continue
            if neg.numel() > 0:
                idx = torch.where(bg)[0]
                best = torchvision.ops.box_iou(anchors[i][idx], neg).max(dim=1).values
                labels[i][idx[best < thr]] = -1.0
            else:
                labels[i][bg] = -1.0
        return labels, matched

    model.rpn.assign_targets_to_anchors = types.MethodType(rpn_assign, model.rpn)

    # In the box head the loss cannot take -1 labels, so the selection of
    # training proposals is rewritten: the fg/bg sampler only draws from
    # labels >= 1 (positive) and == 0 (negative), so proposals marked -1 are
    # never sampled.
    def roi_select(self, proposals, targets):
        self.check_targets(targets)
        dtype, device = proposals[0].dtype, proposals[0].device
        gt_boxes = [t["boxes"].to(dtype) for t in targets]
        gt_labels = [t["labels"] for t in targets]
        proposals = self.add_gt_proposals(proposals, gt_boxes)
        matched_idxs, labels = self.assign_targets_to_proposals(proposals, gt_boxes, gt_labels)
        for i, target in enumerate(targets):
            neg = target.get("neg_boxes", torch.empty((0, 4), device=device)).to(dtype)
            bg = labels[i] == 0
            if not bg.any():
                continue
            if neg.numel() > 0:
                idx = torch.where(bg)[0]
                best = torchvision.ops.box_iou(proposals[i][idx], neg).max(dim=1).values
                labels[i][idx[best < thr]] = -1
            else:
                labels[i][bg] = -1
        pos_inds, neg_inds = self.fg_bg_sampler(labels)
        keep = [torch.where(a | b)[0] for a, b in zip(pos_inds, neg_inds)]
        proposals = [p[k] for p, k in zip(proposals, keep)]
        labels = [l[k] for l, k in zip(labels, keep)]
        matched_idxs = [m[k] for m, k in zip(matched_idxs, keep)]
        matched_gt = []
        for j in range(len(proposals)):
            g = gt_boxes[j]
            if g.numel() == 0:
                g = torch.zeros((1, 4), dtype=dtype, device=device)
            matched_gt.append(g[matched_idxs[j]])
        regression_targets = self.box_coder.encode(matched_gt, proposals)
        return proposals, matched_idxs, labels, regression_targets

    model.roi_heads.select_training_samples = types.MethodType(roi_select, model.roi_heads)
    return model


def apply_sampling_budget(model, cfg):
    """Step 4: number of anchors / proposals sampled per image for the losses."""
    model.rpn.fg_bg_sampler.batch_size_per_image = int(cfg["rpn_batch_size_per_image"])
    model.roi_heads.fg_bg_sampler.batch_size_per_image = int(cfg["box_batch_size_per_image"])
    return model


# --------------------------------------------------------------------- build
def build_model(cfg, image_size, num_classes=2):
    """Build a member from its configuration.

    image_size : side of the images the model will receive (the crop size in
                 training, 512 for evaluation and survey windows). The
                 torchvision transform would otherwise rescale every image to
                 its default minimum size; here it is fixed to the image size,
                 so no image is ever rescaled.
    """
    ts = int(image_size)
    tl = int(cfg["trainable_layers"])
    n_ch = S.N_CHANNELS[cfg["input"]]
    if cfg["backbone"] == "resnet50_coco":
        if n_ch != 3:
            raise ValueError("the ResNet-50 member takes 3 channels")
        model = fasterrcnn_resnet50_fpn(weights="DEFAULT", min_size=ts, max_size=ts,
                                        trainable_backbone_layers=tl)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        model = apply_small_anchors(model, cfg)
        model = apply_partial_supervision(model, cfg)
    elif cfg["backbone"] == "swin_t_imagenet":
        model = FasterRCNN(SwinFPNBackbone(tl), num_classes=num_classes,
                           min_size=ts, max_size=ts)
        model = _widen_swin_input(model, n_ch)
        model = apply_small_anchors(model, cfg)
        model = apply_partial_supervision(model, cfg)
    else:
        raise ValueError("unknown backbone %r" % cfg["backbone"])
    return apply_sampling_budget(model, cfg)


def build_optimizer(model, cfg):
    """SGD (ResNet-50) or AdamW (Swin-T).

    AdamW follows the usual Swin detection recipe: norms, biases and the
    relative position bias tables are exempt from weight decay.
    """
    lr = float(cfg["lr"])
    if cfg["optimizer"] == "sgd":
        params = [p for p in model.parameters() if p.requires_grad]
        return torch.optim.SGD(params, lr=lr, momentum=0.9,
                               weight_decay=float(cfg.get("weight_decay", 5e-4)))
    if cfg["optimizer"] == "adamw":
        decay, no_decay = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim <= 1 or "relative_position_bias_table" in name or "layer_scale" in name:
                no_decay.append(p)
            else:
                decay.append(p)
        return torch.optim.AdamW([{"params": decay, "weight_decay": float(cfg.get("weight_decay", 0.05))},
                                  {"params": no_decay, "weight_decay": 0.0}], lr=lr)
    raise ValueError("unknown optimizer %r" % cfg["optimizer"])


# ------------------------------------------------------------- checkpoints
def save_checkpoint(path, model, cfg, extra=None):
    """Weights plus the member configuration, so a checkpoint is self-describing."""
    torch.save({"model_state_dict": model.state_dict(), "config": dict(cfg),
                **(extra or {})}, path)


def load_member(path, device, image_size=512):
    """Load a released checkpoint: build the model from its own config, load weights.

    Loading is strict: a weight that does not fit the architecture stops the
    script instead of being silently skipped.
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg, image_size)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, cfg
