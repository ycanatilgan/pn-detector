"""From raw fluxes to model input.

Disk format
-----------
A parent patch and a survey window are both float32 arrays of shape
(4, H, W) with the bands in this order:

    0  F814W   (ACS/WFC mosaic, raw counts per second)
    1  F475W   (ACS/WFC mosaic, raw counts per second)
    2  F336W   (WFC3/UVIS visit resampled onto the mosaic grid)
    3  F275W   (same)

Where no UV visit covers a patch, channels 2 and 3 are NaN (see `uv.py`).

Input layouts ("input" key of a member configuration)
-----------------------------------------------------
    3ch_mean : [F814W, (F814W + F475W) / 2, F475W]   -- the ResNet-50 member
    4band    : [F814W, F475W, F336W, F275W]          -- the three Swin-T members

The 3-channel layout feeds the three input channels of an RGB network that
was pre-trained on photographs. The middle channel is the mean of the two
bands. The 4-band layout needs the first
layer of the network to be widened to four channels (see `model.py`).

Stretches ("stretch" key)
-------------------------
    percentile : the 1st and 99th percentiles of the whole input array
                 (all channels together) are mapped to 0 and 1, then
                 clipped. The stretch therefore adapts to the content of
                 each input image (a crop in training, a window in use).
    asinh      : per channel, the median (local sky) is subtracted and the
                 difference is mapped with asinh(d / f0) / asinh(hi / f0)
                 to [-1, 1], then to [0, 1]. The scale (f0, hi) is the same
                 for all images and both bands, so a given flux always gives
                 the same input value and the absolute brightness of a
                 source is kept.
"""
import numpy as np

INPUT_LAYOUTS = ("3ch_mean", "4band")
STRETCHES = ("percentile", "asinh")
# Input layouts that read the UV channels. Models with such an input are only
# trained, evaluated and run where both UV bands have real data.
UV_LAYOUTS = frozenset({"4band"})
N_CHANNELS = {"3ch_mean": 3, "4band": 4}


def derive_input(arr4, layout):
    """Build the channel stack a model sees from a 4-band array.

    The operation is pixel-wise, so deriving before or after cropping gives
    the same result. Only the channels the layout needs are read.
    """
    if layout not in INPUT_LAYOUTS:
        raise ValueError("unknown input layout %r; choose from %s" % (layout, INPUT_LAYOUTS))
    if arr4.shape[0] != 4:
        raise ValueError("expected a 4-band array, got %d channels" % arr4.shape[0])
    f814, f475 = arr4[0], arr4[1]
    if layout == "3ch_mean":
        out = np.stack([f814, (f814 + f475) / np.float32(2.0), f475])
    else:
        out = np.stack([f814, f475, arr4[2], arr4[3]])
    out = out.astype(np.float32)
    if not np.isfinite(out).all():
        # For the 4-band layout this means the UV visit is missing. The data
        # selection should have removed such patches or windows already.
        raise ValueError("non-finite values in the model input (layout %r); "
                         "a UV model was given a patch without UV data" % layout)
    return out


def percentile_stretch(img, p_low=1.0, p_high=99.0):
    """Linear stretch between two percentiles of the whole array, clipped to [0, 1]."""
    lo = np.percentile(img, p_low)
    hi = np.percentile(img, p_high)
    if hi > lo:
        img = (img - lo) / (hi - lo)
    elif hi != 0:
        img = img / hi
    return np.clip(img, 0, 1)


def asinh_stretch(img, f0=0.1, hi=100.0):
    """Sky-subtracted asinh stretch with a fixed flux scale, output in [0, 1].

    The sky level of each channel is its median. Differences beyond +-hi are
    clipped before the transform. With f0 = 0.1 the noise stays in the
    linear part of asinh, and hi = 100 lies far above the brightest PN.
    """
    a = np.asarray(img, dtype=np.float32)
    flat = a.reshape(a.shape[0], -1) if a.ndim == 3 else a.reshape(1, -1)
    sky = np.median(flat, axis=1).reshape((-1,) + (1,) * (a.ndim - 1))
    d = np.clip(a - sky, -hi, hi)
    out = np.arcsinh(d / f0) / np.arcsinh(hi / f0)
    return ((out + 1.0) * 0.5).astype(np.float32)


def apply_stretch(img, cfg):
    """Apply the stretch named in a member configuration."""
    mode = cfg["stretch"]
    if mode == "percentile":
        return percentile_stretch(img, float(cfg.get("p_low", 1.0)),
                                  float(cfg.get("p_high", 99.0)))
    if mode == "asinh":
        return asinh_stretch(img, float(cfg.get("asinh_f0", 0.1)),
                             float(cfg.get("asinh_hi", 100.0)))
    raise ValueError("unknown stretch %r; choose from %s" % (mode, STRETCHES))


def prepare_input(arr4, cfg):
    """4-band window -> stretched model input. Used by evaluation and survey.

    Training does the same two steps (`derive_input`, then `apply_stretch`),
    with the dihedral transform in between, inside `data.PatchDataset`.
    """
    return apply_stretch(derive_input(arr4, cfg["input"]), cfg)
