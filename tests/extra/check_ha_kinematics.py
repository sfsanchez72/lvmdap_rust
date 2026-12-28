"""pek_tools.interpolate_ha_kinematics (LVM-DAP 2.1.6) vs src/gas_velocity_map.rs on real fits of binned frames.

The PM table is not written to the DAP products, so the Halpha columns of each product's NP, PEK and BEST tables
(component C01) are used as the `_pm` columns (`flux_`, `e_flux_`, `vel_`, `disp_` + `Halpha_6562.85_pm`), with the
real PT coordinates. Cases: sn_cut 3, 10, 30, 100 and 1e6 (no anchors: warning, original columns), and with sn_cut 3:
ten NaN coordinates, two anchors only (no linear step), three collinear anchors (rank 1), and four anchors. The
returned velocity and dispersion are compared bit for bit.

Usage: check_ha_kinematics.py REF DAP [DAP ...]
"""
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from check_wls import native_driver  # noqa: E402
import mpl_stub  # noqa: E402
import rs_wire as W  # noqa: E402

REF = sys.argv[1]
sys.path.insert(0, REF)
mpl_stub.install()
from astropy.table import Table  # noqa: E402
from lvmdap.pek_tools import interpolate_ha_kinematics  # noqa: E402
from lvmdap.pek_tools_PM_dependent import interpolate_ha_kinematics as interpolate_ha_kinematics_pmd  # noqa: E402

LINE = "Halpha_6562.85"
DRIVER = W.RUST + r"""
use std::io::{Read, Write};
use wire::*;
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let mut w = W::new(&b);
    let ra = w.farr(); let dec = w.farr(); let pm = w.mtable(); let sn = w.farr()[0]; let key = w.s();
    let r = if key == "PMD" { lvmdap_rs::gas_velocity_map::interpolate_ha_kinematics_pm_dependent(&ra, &dec, &pm, sn) }
            else { lvmdap_rs::gas_velocity_map::interpolate_ha_kinematics(&ra, &dec, &pm, sn, &key) };
    let o = match r {
        Ok((v, s)) => format!("V {}\nS {}\n", hxs(&v), hxs(&s)),
        Err(e) => format!("ERR {e}\n"),
    };
    std::io::stdout().write_all(o.as_bytes()).unwrap();
}
"""


def hx(v):
    return ",".join(f"{np.float64(x).view(np.uint64):016x}" for x in np.ravel(v))


def main():
    n = ok = 0
    with native_driver(None, DRIVER, features="openblas64 qhull") as run:
        for path in sys.argv[2:]:
            name = Path(path).name.split(".")[0]
            pt = Table.read(path, hdu="PT")
            for method, hdu, suf in (("NP", "NP_ELINES_R_1_C01", ""), ("PEK", "PEK_ELINES_R_1_C01", "_pek"),
                                     ("BEST", "BEST_ELINES_R_1_C01", "_best")):
                src = Table.read(path, hdu=hdu)
                pm = Table({f"{q}_{LINE}_pm": np.asarray(src[f"{q}_{LINE}{suf}_C01"], float)
                            for q in ("flux", "e_flux", "vel", "disp")})
                ra0 = np.asarray(pt["ra"], float)
                dec0 = np.asarray(pt["dec"], float)
                with np.errstate(all="ignore"):
                    sn_all = np.asarray(pm[f"flux_{LINE}_pm"]) / np.asarray(pm[f"e_flux_{LINE}_pm"])
                good = np.flatnonzero(np.isfinite(sn_all) & (sn_all > 3) & np.isfinite(pm[f"vel_{LINE}_pm"])
                                      & (np.asarray(pm[f"disp_{LINE}_pm"]) > 0))
                cases = [(f"sn{c:g}", c, ra0, dec0, pm) for c in (3.0, 10.0, 30.0, 100.0, 1e6)]
                ra1 = ra0.copy()
                ra1[::11] = np.nan
                cases.append(("nan_coords", 3.0, ra1, dec0, pm))
                for label, keep in (("two_anchors", good[:2]), ("four_anchors", good[:4])):
                    t = pm.copy()
                    drop = np.setdiff1d(np.arange(len(t)), keep)
                    t[f"e_flux_{LINE}_pm"][drop] = np.inf
                    cases.append((label, 3.0, ra0, dec0, t))
                if len(good) >= 3:
                    ra2, dec2 = ra0.copy(), dec0.copy()
                    k = good[:3]
                    ra2[k] = ra0[k[0]] + np.array([0.0, 0.01, 0.02])
                    dec2[k] = dec0[k[0]] + np.array([0.0, 0.005, 0.01])
                    t = pm.copy()
                    drop = np.setdiff1d(np.arange(len(t)), k)
                    t[f"e_flux_{LINE}_pm"][drop] = np.inf
                    cases.append(("collinear3", 3.0, ra2, dec2, t))
                # pek_tools_PM_dependent variant: line key fixed to Halpha_6562.85; also a table whose columns
                # carry the old name without the trailing zero (Halpha_6562.8x, matched within 0.004 A).
                t_old = Table({k.replace(LINE, "Halpha_6562.851"): pm[k] for k in pm.colnames})
                cases_pmd = [(lab + ":pmd", cut, ra, dec, t) for lab, cut, ra, dec, t in cases]
                cases_pmd.append(("old_names:pmd", 3.0, ra0, dec0, t_old))
                for label, cut, ra, dec, t in cases + cases_pmd:
                    tp = Table({"ra": ra, "dec": dec})
                    pmd = label.endswith(":pmd")
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            if pmd:
                                v, s = interpolate_ha_kinematics_pmd(tp, t, sn_cut=cut)
                            else:
                                v, s = interpolate_ha_kinematics(tp, t, sn_cut=cut, line_key=LINE)
                        want = f"V {hx(v)}\nS {hx(s)}\n"
                    except Exception as e:  # noqa: BLE001
                        want = f"ERR {type(e).__name__}: {e}\n"
                    got = run(W.farr(ra) + W.farr(dec) + W.mtable(t) + W.farr(np.array([cut]))
                              + W.pyval("PMD" if pmd else LINE)).decode()
                    n += 1
                    if got == want:
                        ok += 1
                    else:
                        print(f"{name}:{method}:{label}: MISMATCH {want[:160]!r} | {got[:160]!r}")
            print(f"{name}: {ok}/{n}")
    print(f"interpolate_ha_kinematics (pek_tools and pek_tools_PM_dependent): {ok}/{n} cases identical on real fits")
    sys.exit(0 if ok == n else 1)


main()
