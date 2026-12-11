"""Stage a2: one table of all cataloged PNe in the mosaics.

Input
-----
  data/simbad_catalog_all.csv     stage a1
  data/m06_merrett2006.csv        Merrett et al. (2006), VizieR J/MNRAS/369/120
                                  (downloaded if missing)
  --dolphot-positions CSV         optional: PNe with known positions measured
                                  on HST (columns Name, tile, x_image,
                                  y_image). They are matched within 60 px
                                  (3") and their positions are preferred in
                                  stage a4.

Every PN starts from its raw catalog position. The [O III] 5007 magnitude
m5007 is taken from Merrett et al. (2006) for PNe within 2" of one of their
objects; stage a3 needs it to find the PN on the HST image.

Output: data/pn_master.csv

Usage:
    python scripts/a2_build_pn_master.py
    python scripts/a2_build_pn_master.py --otype PN,PN?
"""
import argparse
import os

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from scipy.spatial import cKDTree

CATALOG = "data/simbad_catalog_all.csv"
M06 = "data/m06_merrett2006.csv"
OUT = "data/pn_master.csv"
MATCH_PX = 60          # 3", match to the optional HST positions
M06_ARCSEC = 2.0       # match to Merrett et al. (2006)


def load_m06(path):
    if os.path.exists(path):
        m06 = pd.read_csv(path)
    else:
        from astroquery.vizier import Vizier
        print("[+] downloading Merrett et al. (2006) from VizieR (J/MNRAS/369/120)")
        m06 = Vizier(row_limit=-1, columns=["**"]).get_catalogs("J/MNRAS/369/120")[0].to_pandas()
        m06.to_csv(path, index=False)
    c = SkyCoord(m06["RAJ2000"].values, m06["DEJ2000"].values, unit=(u.hourangle, u.deg))
    return m06, c


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--otype", default="PN", help="SIMBAD types to include, comma separated")
    ap.add_argument("--dolphot-positions", default=None)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    want = [t.strip().upper() for t in a.otype.split(",")]

    cat = pd.read_csv(CATALOG)
    cat = cat[(cat["has_data"] == True)                               # noqa: E712
              & cat["otype"].astype(str).str.upper().isin(want)].copy()
    m = pd.DataFrame({
        "Name": cat["main_id"].astype(str).str.strip(),
        "otype": cat["otype"], "ra": cat["ra"], "dec": cat["dec"],
        "part": cat["part"].astype(int),
        "tile": "Part" + cat["part"].astype(int).astype(str),
        "x_image": cat["x"].round(2), "y_image": cat["y"].round(2),
    }).reset_index(drop=True)
    print("[+] SIMBAD %s on data: %d" % ("/".join(want), len(m)))

    m["x_dolphot"] = np.nan
    m["y_dolphot"] = np.nan
    if a.dolphot_positions:
        lab = pd.read_csv(a.dolphot_positions)
        lab["part"] = lab["tile"].astype(str).str.lower().str.extract(r"part(\d)").astype(float)
        lab = lab.dropna(subset=["x_image", "y_image", "part"])
        for p in sorted(m["part"].unique()):
            mi, li = m.index[m["part"] == p], lab[lab["part"] == p]
            if not len(li) or not len(mi):
                continue
            d, j = cKDTree(np.c_[li.x_image, li.y_image]).query(
                np.c_[m.loc[mi, "x_image"], m.loc[mi, "y_image"]])
            hit = d <= MATCH_PX
            m.loc[mi[hit], "x_dolphot"] = li["x_image"].values[j[hit]]
            m.loc[mi[hit], "y_dolphot"] = li["y_image"].values[j[hit]]
        print("[+] PNe with an HST position: %d" % int(m["x_dolphot"].notna().sum()))

    m06, c06 = load_m06(M06)
    cc = SkyCoord(m["ra"].values * u.deg, m["dec"].values * u.deg)
    idx, sep, _ = cc.match_to_catalog_sky(c06)
    ok = sep.arcsec <= M06_ARCSEC
    m["m5007"] = np.nan
    m.loc[ok, "m5007"] = m06["m5007"].values[idx[ok]]
    m.loc[ok, "m06_sep_arcsec"] = sep.arcsec[ok].round(3)
    print("[+] PNe with m5007 from Merrett et al. (2006): %d" % int(ok.sum()))

    m = m.sort_values(["part", "Name"]).reset_index(drop=True)
    m.to_csv(a.out, index=False)
    print("[+] %s: %d PNe" % (a.out, len(m)))


if __name__ == "__main__":
    main()
