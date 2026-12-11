# Weights

The trained weights of the four members are distributed through Zenodo,
[doi:10.5281/zenodo.23435096](https://doi.org/10.5281/zenodo.23435096), together
with the candidate list of the paper. Place the files here:

```
weights/r50_3ch_percentile_c128.pth
weights/swint_4band_percentile_c128.pth
weights/swint_4band_asinh_c128.pth
weights/swint_4band_percentile_c64.pth
```

Each file holds the weights and the member configuration, so
`pndet.model.load_member(path, device)` rebuilds the model without other files.
The weights are those of the last (25th) epoch of training on all labeled data.
