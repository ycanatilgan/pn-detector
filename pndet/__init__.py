"""pndet: detection of planetary nebula (PN) candidates in HST broad-band images.

The package holds the parts of the pipeline that more than one script needs:

    geometry   crop geometry, dihedral transforms, label boxes
    stretch    how raw fluxes become model input (one function for all stages)
    uv         UV visit index and resampling of UV visits onto the mosaic grid
    mosaics    file names of the optical mosaics and cutting of 4-band arrays
    data       parent-patch dataset, data split, balanced sampler
    model      Faster R-CNN members (ResNet-50 or Swin-T), partial supervision
    sky        pixel to sky conversion used by the evaluation
    metrics    precision at a list length (P@L) over distinct sky objects
    config     loading and checking of member configuration files

Every stage of the pipeline (training, evaluation and the survey) builds its
input through the same functions of `stretch`, so all stages give a model the
same kind of input.
"""

__version__ = "1.0.0"
