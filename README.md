# PN candidates in M31 from HST broad-band images

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25087405.svg)](https://doi.org/10.5281/zenodo.25087405)

Code and trained models for the search for planetary nebula (PN) candidates in the
*HST* PHAT and PHAST mosaics of M31 with an ensemble of Faster R-CNN detectors.

> Atılgan et al., *Newly Identified Planetary Nebula Candidates in M31 using
> Deep-Learning Search of Hubble Space Telescope Images*,
> [arXiv:2610.24554](https://arxiv.org/abs/2610.24554)

The paper describes the data, the method and the results. This repository holds
the code of each stage, the trained weights of the four detectors, the weights
of a second, UV-free ensemble (see below) and the candidate list of the paper. Each release is archived on Zenodo,
[doi:10.5281/zenodo.25087405](https://doi.org/10.5281/zenodo.25087405).

The weights are stored in parts below the GitHub file size limit. Join them once
after cloning (Python only, no other package needed):

```bash
python weights/join_weights.py
```

## Contents

```
pndet/                 library used by all stages
  stretch.py           raw fluxes -> model input
  geometry.py          crops, dihedral augmentation, label boxes
  uv.py                UV visit index and resampling
  mosaics.py           optical mosaics and 4-band windows
  data.py              patch dataset, spatial split, balanced sampler
  model.py             Faster R-CNN members, small anchors, partial supervision
  sky.py, metrics.py   P@L over distinct sky objects
  config.py            member configuration files
configs/members/       the members of the two ensembles
scripts/               the pipeline, stage by stage (see below)
data/                  small input tables (see data/README.md)
weights/               trained weights of all members (see weights/README.md)
candidates/            the 400 highest-ranked candidates of the paper
                       (table and HST cutouts, see candidates/README.txt)
```

## The ensembles

### Delivered ensemble (the paper)

| Member | Backbone (pre-training) | Input | Stretch | Crop |
|---|---|---|---|---|
| `r50_3ch_percentile_c128` | ResNet-50-FPN (COCO, whole detector) | F814W, mean, F475W | percentile | 128 px |
| `swint_4band_percentile_c128` | Swin-T (ImageNet-1k, backbone only) | F814W, F475W, F336W, F275W | percentile | 128 px |
| `swint_4band_asinh_c128` | Swin-T (ImageNet-1k, backbone only) | same | asinh | 128 px |
| `swint_4band_percentile_c64` | Swin-T (ImageNet-1k, backbone only) | same | percentile | 64 px |

All settings of a member are in `configs/members/*.json`; the keys are explained
in `pndet/config.py`.

The released weights were trained on all labeled data (Train, Val and Test) and
are the models used for the survey. The validation and test results of the paper
are for models with the same settings trained on the Train part only.

### UV-free ensemble

| Member | Backbone (pre-training) | Input | Stretch | Crop | Trained on |
|---|---|---|---|---|---|
| `r50_3ch_percentile_c128` | ResNet-50-FPN (COCO, whole detector) | F814W, mean, F475W | percentile | 128 px | all labeled data |
| `r50_3ch_percentile_c64` | ResNet-50-FPN (COCO, whole detector) | same | percentile | 64 px | all labeled data |
| `swint_3ch_percentile_c128` | Swin-T (ImageNet-1k, backbone only) | same | percentile | 128 px | Train part |
| `swint_3ch_percentile_c64` | Swin-T (ImageNet-1k, backbone only) | same | percentile | 64 px | Train part |

None of these members reads the UV bands, so the ensemble runs on every window
with optical data, including images without UV coverage or with UV inputs
unlike those of the training data. Its members were chosen from models without
UV input by the same selection rule as the delivered ensemble, applied to the
M31 validation part. The first member is the same model as in the delivered
ensemble. The two Swin-T members were trained on the Train part only, because no
three-channel Swin-T model was trained on all labeled data.

## Pipeline

Each stage is one script. The default paths assume the repository root as the
working directory.

| Stage | Script | Output |
|---|---|---|
| a1 | `scripts/a1_fetch_simbad.py` | SIMBAD objects in the footprint |
| a2 | `scripts/a2_build_pn_master.py` | table of cataloged PNe with m5007 |
| a3 | `scripts/a3_recenter_pne.py` | PN positions found on the HST image |
| a4 | `scripts/a4_prepare_coordinates.py` | labeled positives and negatives |
| b1 | `scripts/b1_build_uv_index.py` | footprints of the UV visit files |
| b2 | `scripts/b2_extract_patches.py` | 4-band 512 px parent patch per source |
| b3 | `scripts/b3_spatial_split.py` | balanced spatial Train/Val/Test split |
| c | `scripts/c_train.py` | one trained member |
| d | `scripts/d_evaluate.py` | P@L of a member on Val or Test windows |
| e1 | `scripts/e1_survey_scan.py` | raw detections of all members over the mosaics |
| e2 | `scripts/e2_build_catalog.py` | merged, ranked candidate list |

### Run the released models on the survey

```bash
pip install -r requirements.txt
python weights/join_weights.py
export PN_MOSAIC_DIR=/path/to/mosaics
python scripts/b1_build_uv_index.py --uv-dir /path/to/uv_visits
python scripts/e1_survey_scan.py --out survey --checkpoints \
    weights/r50_3ch_percentile_c128.pth weights/swint_4band_percentile_c128.pth \
    weights/swint_4band_asinh_c128.pth weights/swint_4band_percentile_c64.pth
python scripts/e2_build_catalog.py --scan survey --out survey/catalog
```

For the UV-free ensemble, give its four checkpoints instead:

```bash
python scripts/e1_survey_scan.py --out survey_uvfree --checkpoints \
    weights/r50_3ch_percentile_c128.pth weights/r50_3ch_percentile_c64.pth \
    weights/swint_3ch_percentile_c128.pth weights/swint_3ch_percentile_c64.pth
python scripts/e2_build_catalog.py --scan survey_uvfree --out survey_uvfree/catalog
```

All models expect optical images with 0.05 arcsec pixels, as in the PHAST mosaics.
Images with another pixel scale should first be resampled to this scale with
flux conservation.

### Train and evaluate a member

```bash
python scripts/c_train.py --config configs/members/r50_3ch_percentile_c128.json --out runs/r50
python scripts/d_evaluate.py --checkpoint runs/r50/last.pth --split Val --out eval/r50_val
```

Add `--all-data` to `c_train.py` to train on all labeled data, as for the
released weights.

## Input data

- **Optical mosaics.** F475W and F814W from the combined mosaics `m31-all-part1`
  to `part4` of the PHAST high-level science products
  ([doi:10.17909/aa43-mt38](https://doi.org/10.17909/aa43-mt38)). The scripts
  expect `Part{p}.fits` (F475W) and `F814_Part{p}_aligned_final.fits` (F814W
  shifted onto the F475W pixel grid, as described in the paper).
- **UV visits.** WFC3/UVIS F336W and F275W single-visit products of the Hubble
  Advanced Products (MAST), in `<uv_dir>/F336W/` and `<uv_dir>/F275W/`.
- **Catalogs.** SIMBAD (stage a1) and Merrett et al. (2006), VizieR
  J/MNRAS/369/120 (stage a2).

See `data/README.md` for the tables distributed with the repository.

## Definitions

- **Parent patch**: the stored 512 x 512 px image of one labeled source.
- **Crop**: the 64 or 128 px training input cut from a parent patch.
- **Window**: a 512 x 512 px image on which a trained model is run, either a
  validation or test parent patch or a tile of the survey grid.
- **P@L**: the fraction of known PNe among the first L distinct objects of a
  ranked list (`pndet/metrics.py`).

## Software

Tested with Python 3.12, PyTorch 2.15, torchvision 0.29, NumPy 2.5, pandas 3.1,
SciPy 1.18 and Astropy 8.0.

## Citation

If you use this code, the weights or the candidate list, please cite the paper
([arXiv:2610.24554](https://arxiv.org/abs/2610.24554)) and the Zenodo record
([doi:10.5281/zenodo.25087405](https://doi.org/10.5281/zenodo.25087405)).

## License

The code is under the MIT license (`LICENSE`). The weights and the candidate
list are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
