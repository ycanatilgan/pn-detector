"""Join the weight parts into the seven checkpoint files and check their MD5.

GitHub does not accept files larger than 100 MB, so each checkpoint is stored
as numbered parts (<name>.pth.part1, .part2, ...). Run once after cloning or
unpacking the release:

    python weights/join_weights.py

The script writes weights/<name>.pth next to the parts and stops with an error
if a checksum does not match.

    python weights/join_weights.py --split   # make the parts (maintainers)
"""
import argparse
import glob
import hashlib
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
PART_SIZE = 48 * 1024 * 1024      # below the 50 MB warning limit of GitHub

MD5 = {
    "r50_3ch_percentile_c128.pth": "e59a23b4b87f6cb1966f02ea8b0e7ced",
    "swint_4band_percentile_c128.pth": "d23164001885cf8fb0d69235ca94d605",
    "swint_4band_asinh_c128.pth": "1a07478ea5b44cdad172f671c627dd51",
    "swint_4band_percentile_c64.pth": "fc583dc972e5a875ec3794c1b9a6adf6",
    # UV-free ensemble (added in v1.1.0); r50_3ch_percentile_c128 above belongs to both ensembles
    "r50_3ch_percentile_c64.pth": "46ac64a8657a336ac436bee0567e0cdb",
    "swint_3ch_percentile_c128.pth": "f9bb8de40e8588194e61a76a0de586d0",
    "swint_3ch_percentile_c64.pth": "7afa69cc17221ba0e870906f05139689",
}


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def parts_of(name):
    """Parts of one checkpoint in numeric order (part10 after part9)."""
    found = glob.glob(os.path.join(HERE, name + ".part*"))
    return sorted(found, key=lambda p: int(re.search(r"\.part(\d+)$", p).group(1)))


def join():
    for name, expected in MD5.items():
        out = os.path.join(HERE, name)
        if os.path.exists(out) and md5_of(out) == expected:
            print("[ok] %s already joined" % name)
            continue
        parts = parts_of(name)
        if not parts:
            raise SystemExit("no parts found for %s" % name)
        with open(out, "wb") as f:
            for p in parts:
                with open(p, "rb") as src:
                    f.write(src.read())
        got = md5_of(out)
        if got != expected:
            os.remove(out)
            raise SystemExit("MD5 mismatch for %s (%s, expected %s)" % (name, got, expected))
        print("[ok] %s joined from %d parts" % (name, len(parts)))


def split():
    for name, expected in MD5.items():
        path = os.path.join(HERE, name)
        if md5_of(path) != expected:
            raise SystemExit("MD5 of %s does not match the table" % name)
        for old in parts_of(name):
            os.remove(old)
        with open(path, "rb") as f:
            k = 0
            while True:
                block = f.read(PART_SIZE)
                if not block:
                    break
                k += 1
                with open("%s.part%d" % (path, k), "wb") as out:
                    out.write(block)
        print("[ok] %s -> %d parts" % (name, k))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", action="store_true", help="split the checkpoints into parts")
    a = ap.parse_args()
    split() if a.split else join()
