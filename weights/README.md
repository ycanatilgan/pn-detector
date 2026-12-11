# Weights

The trained weights of the four ensemble members. GitHub does not accept files
larger than 100 MB, so each checkpoint is stored in four parts
(`<name>.pth.part1` to `.part4`). Join them once after cloning or unpacking:

```bash
python weights/join_weights.py
```

This writes the four checkpoints below and checks their MD5. It needs only
Python, no other package.

| File | MD5 |
|---|---|
| `r50_3ch_percentile_c128.pth` | `e59a23b4b87f6cb1966f02ea8b0e7ced` |
| `swint_4band_percentile_c128.pth` | `d23164001885cf8fb0d69235ca94d605` |
| `swint_4band_asinh_c128.pth` | `1a07478ea5b44cdad172f671c627dd51` |
| `swint_4band_percentile_c64.pth` | `fc583dc972e5a875ec3794c1b9a6adf6` |

The parts can also be joined by hand, in numeric order, for example
`cat r50_3ch_percentile_c128.pth.part{1..4} > r50_3ch_percentile_c128.pth`
(Linux, macOS) or
`copy /b r50_3ch_percentile_c128.pth.part1+r50_3ch_percentile_c128.pth.part2+r50_3ch_percentile_c128.pth.part3+r50_3ch_percentile_c128.pth.part4 r50_3ch_percentile_c128.pth`
(Windows).

Each checkpoint holds the weights and the member configuration, so
`pndet.model.load_member(path, device)` rebuilds the model without other files.
The weights are those of the last (25th) epoch of training on all labeled data.
They are under the CC BY 4.0 license.
