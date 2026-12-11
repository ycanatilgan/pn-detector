# Data tables

Large inputs (mosaics, UV visits, parent patches) are not part of the repository.

| File | Made by | Content |
|---|---|---|
| `simbad_catalog_all.csv` | a1 | SIMBAD objects in the footprint, with mosaic pixels |
| `m06_merrett2006.csv` | a2 | Merrett et al. (2006), VizieR J/MNRAS/369/120 |
| `pn_master.csv` | a2 | cataloged PNe with m5007 |
| `pn_master_recentered.csv` | a3 | PN positions found on the HST image |
| `processed_coordinates.csv` | a4 | labeled positives and negatives (included) |
| `uv_visit_index.json` | b1 | footprints of the UV visit files |
| `patches/patches.csv` | b2, b3 | patch table with labeled neighbors and the split |
| `eval_windows.csv` | (included) | the validation and test windows of the paper |

`processed_coordinates.csv` is the labeled set of the paper (stage a4 with
`--exclude EmO`, 639 positives and 7994 negatives before patches at the mosaic
edge are dropped).

`eval_windows.csv` lists the windows on which the validation and test numbers
of the paper were measured: 903 Val and 1512 Test parent patches with UV
coverage, given by the source at their center (71 and 114 of them are centered
on a known PN). The column `window` is the order in which they were evaluated.
