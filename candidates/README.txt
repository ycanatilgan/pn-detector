Supplementary data for
"Newly Identified Planetary Nebula Candidates in M31 using Deep-Learning Search of
Hubble Space Telescope Images"
Y. C. Atilgan, A. Demirci, N. Aksaker, A. A. Elmas, M. Sarigul, A. Akyuz

Files
-----
m31_pn_candidates_top400.pdf
    HST cutouts of the 400 highest-ranked candidates of the discovery list
    (F814W, F475W, F336W, F275W and two color composites; 2.4 arcsec on a side,
    the 0.7 arcsec box marks the candidate). The first page shows seven known PNe
    from the training labels, chosen from different regions of the galaxy and over
    a range of brightness, for comparison.

m31_pn_candidates_top400.csv
    The same 400 candidates as a table (one row per candidate).

Columns of m31_pn_candidates_top400.csv
---------------------------------------
Rank        Rank in the discovery list (1 = highest PN score)
RAdeg       Right ascension, J2000 (deg)
DEdeg       Declination, J2000 (deg)
PNscore     PN score of the ensemble
Nmem        Number of the four ensemble members that ranked the candidate
SIMBADtype  SIMBAD object type of the matched object (empty: no match)
SIMBADname  SIMBAD identifier of the matched object
MatchType   Object type of a possible match from the VizieR/NED search
MatchSep    Separation of that possible match (arcsec)
CRcheck     Cosmic-ray check on independent F475W exposures:
            real, real_other_band, cosmic, undecided, not_testable
Nexp        Number of independent F475W exposures used in the check
OIII        MegaCam [O III] measurement: detected, marginal, not_detected, not_covered
m5007       Calibrated [O III] magnitude (detected or marginal)
m5007lim    5-sigma lower limit on m5007 for a non-detection
Class       Result of the catalog search:
            known_SIMBAD, known_literature, non_PN, unknown
            (unknown: no known counterpart; "discovery candidate" in the article)
StarMatch   1 if the position matches a star catalog entry
XrayMatch   1 if the position matches an X-ray source

License: CC BY 4.0
