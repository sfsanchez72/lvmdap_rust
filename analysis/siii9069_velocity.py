"""[S III] 9069 rest-wavelength check (30 Dec 2026, owner note NOTE_RUST_SIII9069_wavelength.md).

usage: siii9069_velocity.py DAP [DAP ...]
For each DAP product prints, per method (NP, PEK, BEST, component C01), the median velocity of [S III] 9069, [S III]
9531 and the Paschen lines 9015, 9229 and 9546 minus that of Halpha, in fibres with S/N > 10 in both lines (S/N =
flux / e_flux), and the median flux of [S III] 9069. The column name of [S III] 9069 is found by prefix
([SIII]_9068.60 before 3.2.2, [SIII]_9069.00 after).
"""
import sys
import numpy as np
from astropy.io import fits

METHODS = [("NP", "", "NP_ELINES_{}_C01"), ("PEK", "_pek", "PEK_ELINES_{}_C01"), ("BEST", "_best", "BEST_ELINES_{}_C01")]


def table(h, pattern, key):
    for x in h:
        if x.name.startswith(pattern.split("{}")[0]) and x.name.endswith(pattern.split("{}")[1]) and hasattr(x.data, "columns"):
            for n in x.columns.names:
                if n.startswith("vel_") and key in n:
                    return x.data, n[4:]
    return None, None


def column(h, pattern, key, q, suffix):
    data, name = table(h, pattern, key)
    if data is None:
        return None, None
    base = name[: -len(suffix + "_C01")] if suffix else name[: -len("_C01")]
    def get(prefix):
        return np.asarray(data[f"{prefix}_{base}{suffix}_C01"], float)
    return get, base


for path in sys.argv[1:]:
    h = fits.open(path)
    print(f"== {path}")
    for method, suffix, pattern in METHODS:
        ha, _ = column(h, pattern, "Halpha_6562.85", "vel", suffix)
        if ha is None:
            continue
        sn_ha = ha("flux") / ha("e_flux")
        out = []
        for key in ("[SIII]_906", "[SIII]_9530", "HI_9014", "HI_9229", "HI_9545"):
            g, base = column(h, pattern, key, "vel", suffix)
            if g is None:
                continue
            m = np.isfinite(g("vel")) & np.isfinite(ha("vel")) & (g("flux") / g("e_flux") > 10) & (sn_ha > 10)
            d = np.median(g("vel")[m] - ha("vel")[m]) if m.any() else np.nan
            extra = f" flux {np.median(g('flux')[m]):.4g}" if key == "[SIII]_906" and m.any() else ""
            out.append(f"{base}: {d:+.1f} km/s ({m.sum()}){extra}")
        print(f"  {method:4s} " + "; ".join(out))
