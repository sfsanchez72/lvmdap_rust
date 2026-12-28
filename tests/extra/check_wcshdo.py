"""`WCS(header).celestial.to_header(relax=True)` (astropy 7.2 / bundled WCSLIB) vs `cube_write::celestial_to_header`
(src/cube_write.rs + src/wcslib_cel.rs).

Headers: the celestial part of the pinned lvm-dap-3dcube-gen cube headers (binned SFrames 3489, 6109, 9379 when given),
and variants of each: every projection code (with the PV2_1 the conic ones need, LATPOLE dropped where the cube's
explicit LATPOLE makes `celset` fail), CD and PC rotations, partial PC, CD3_3 only (cdfix), CROTA2 with square and
non-square pixels, CROTA1, PV cards, DEC first, Galactic/ecliptic/helioecliptic/supergalactic/generic axes,
RADESYS/EQUINOX combinations, small CDELT (exponent text), LONPOLE/LATPOLE given or not, CRVAL2 = 90 and -89,
|CRVAL2| > 90 (zenithal: the exact celset text; CAR: listed, astropy accepts it), RA coupled with axis 3. Compared: the header card images (`Header.tostring()`) or the exception class
and message; any Unsupported fails, except those listed in LISTED.

usage: check_wcshdo.py REF CUBE.fits [CUBE.fits ...]
"""
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver  # noqa: E402

REF = sys.argv[1]
sys.path.insert(0, REF)
from astropy.io import fits  # noqa: E402
from astropy.wcs import WCS  # noqa: E402

warnings.simplefilter("ignore")
LISTED = ("cunit_arcsec", "radesys_gappt", "pv1", "velosys", "dec100_car")

DRIVER = r'''
use std::io::BufRead;
fn main() {
    for line in std::io::stdin().lock().lines() {
        let p = line.unwrap();
        let hdus = lvmdap_rs::pyfits::read_hdus(std::path::Path::new(&p)).unwrap();
        match lvmdap_rs::cube_write::celestial_to_header(&hdus[0].header) {
            Ok(h) => println!("OK\t{}", h.tostring().unwrap()),
            Err(e) => println!("ERR\t{}", e.replace('\n', " ")),
        }
    }
}
'''

CODES = "AZP SZP TAN STG SIN ARC ZPN ZEA AIR CYP CEA CAR MER SFL PAR MOL AIT COP COE COD COO BON PCO TSC CSC QSC HPX XPH".split()


def variants(base):
    t = np.radians(30.0)
    out = {"base": {}}
    for c in CODES:
        kw = {"CTYPE1": f"RA---{c}", "CTYPE2": f"DEC--{c}"}
        if c in ("COP", "COE", "COD", "COO", "BON"):
            kw["PV2_1"] = 45.0
        if c == "ZPN":
            kw.update(PV2_1=1.0, PV2_3=0.2)
        out[f"prj_{c}"] = kw
        if c not in ("TAN", "SIN", "ZEA", "ARC", "STG", "AZP", "SZP", "ZPN", "AIR"):
            out[f"prj_{c}_nolat"] = dict(kw, LATPOLE=None, LONPOLE=None)
            out[f"prj_{c}_south"] = dict(kw, LATPOLE=None, LONPOLE=None, CRVAL2=-33.3)
    c1, c2 = base["CDELT1"], base["CDELT2"]
    out.update({
        "cd": dict(CDELT1=None, CDELT2=None, CD1_1=c1 * np.cos(t), CD1_2=-c2 * np.sin(t), CD2_1=c1 * np.sin(t), CD2_2=c2 * np.cos(t)),
        "pc": dict(PC1_1=np.cos(t), PC1_2=-np.sin(t), PC2_1=np.sin(t), PC2_2=np.cos(t)),
        "pc_partial": dict(PC1_2=0.3), "pc_diag": dict(PC1_1=1.0, PC2_2=1.0), "pc_and_cd": dict(PC1_2=0.2, CD1_1=0.5),
        "cd33": dict(CDELT3=None, CD3_3=base.get("CDELT3", 0.5)),
        "crota": dict(CROTA2=25.0), "crota_rect": dict(CROTA2=-37.5, CDELT2=c2 * 1.7), "crota_zero": dict(CROTA2=0.0),
        "crota90": dict(CROTA2=90.0), "crota1": dict(CROTA1=10.0),
        "sin_pv": dict(CTYPE1="RA---SIN", CTYPE2="DEC--SIN", PV2_1=0.1, PV2_2=-0.05),
        "swap": dict(CTYPE1="DEC--TAN", CTYPE2="RA---TAN", CRVAL1=base["CRVAL2"], CRVAL2=base["CRVAL1"], LATPOLE=None),
        "gal": dict(CTYPE1="GLON-TAN", CTYPE2="GLAT-TAN", RADESYS=None), "ecl": dict(CTYPE1="ELON-TAN", CTYPE2="ELAT-TAN"),
        "helio": dict(CTYPE1="HLON-TAN", CTYPE2="HLAT-TAN", RADESYS=None),
        "sgal": dict(CTYPE1="SLON-ZEA", CTYPE2="SLAT-ZEA", RADESYS=None), "xlon": dict(CTYPE1="XLON-TAN", CTYPE2="XLAT-TAN", RADESYS=None),
        "uvln": dict(CTYPE1="UVLN-TAN", CTYPE2="UVLT-TAN", RADESYS=None),
        "eq1950": dict(RADESYS=None, EQUINOX=1950.0), "eq2000": dict(RADESYS=None, EQUINOX=2000.0),
        "fk5": dict(RADESYS="FK5"), "fk4": dict(RADESYS="FK4"), "fk4noe": dict(RADESYS="FK4-NO-E"),
        "fk5_eq": dict(RADESYS="FK5", EQUINOX=2010.0), "icrs_eq": dict(EQUINOX=2000.0), "noradesys": dict(RADESYS=None),
        "small": dict(CDELT1=-5.5555555555556e-05, CDELT2=5.5555555555556e-05),
        "nolonpole": dict(LONPOLE=None), "nolatpole": dict(LATPOLE=None), "lonpole0": dict(LONPOLE=0.0),
        "lonpole170": dict(LONPOLE=170.0), "latpole30": dict(LATPOLE=30.0),
        "dec90": dict(CRVAL2=90.0, LONPOLE=None, LATPOLE=None), "dec_m89": dict(CRVAL2=-89.0, LATPOLE=None),
        "dec100": dict(CRVAL2=100.0, LATPOLE=None), "dec_m95_zea": dict(CTYPE1="RA---ZEA", CTYPE2="DEC--ZEA", CRVAL2=-95.0),
        "dec100_car": dict(CTYPE1="RA---CAR", CTYPE2="DEC--CAR", CRVAL2=100.0, LATPOLE=None),
        "couple": dict(PC1_3=0.1), "nocunit": dict(CUNIT1=None, CUNIT2=None), "nocrpix": dict(CRPIX1=None),
        "cunit_arcsec": dict(CUNIT1="arcsec", CUNIT2="arcsec"), "radesys_gappt": dict(RADESYS="GAPPT"),
        "pv1": dict(PV1_1=0.0),
        "date": {"DATE-OBS": "2014-09-19T07:53:44.383"}, "date_only": {"DATE-OBS": "2015-01-01"},
        "date_us": {"DATE-OBS": "2023-09-20T03:12:34.56789"}, "mjd": {"MJD-OBS": 57000.123456789},
        "mjd_int": {"MJD-OBS": 57000.0}, "mjd_2400": {"MJD-OBS": 59999.999999999},
        "date_mjd_bad": {"DATE-OBS": "2015-01-01T00:00:00", "MJD-OBS": 57000.1},
        "crder": {"CRDER1": 2e-5, "CSYER2": 3e-5, "CRDER3": 0.026}, "timesys": {"TIMESYS": "UTC", "DATE-OBS": "2015-01-01T00:00:00"},
        "muse": {"CDELT1": None, "CDELT2": None, "CD1_1": -5.5555555555556e-05, "CD2_2": 5.5555555555556e-05, "CD1_2": 0.0,
                 "CD2_1": 0.0, "CD3_3": 1.25, "CD1_3": 0.0, "CD2_3": 0.0, "CD3_1": 0.0, "CD3_2": 0.0, "CDELT3": None,
                 "CTYPE3": "AWAV", "CSYER1": 1e-5, "CSYER2": 1e-5, "RADESYS": "FK5", "EQUINOX": 2000.0,
                 "MJD-OBS": 56919.32898591, "DATE-OBS": "2014-09-19T07:53:44.383"},
        "velosys": {"VELOSYS": 12.0},
    })
    return out


def main():
    cubes = sys.argv[2:]
    files, labels = [], []
    tmp = Path(tempfile.mkdtemp(prefix="wcshdo-", dir="."))
    for cube in cubes:
        with fits.open(cube) as h:
            src = h["FLUX"].header
            keep = [k for k in src if k[:5] in ("WCSAX", "CRPIX", "CDELT", "CUNIT", "CTYPE", "CRVAL") or k in
                    ("LONPOLE", "LATPOLE", "MJDREF", "RADESYS", "SPECSYS")]
            base = {k: src[k] for k in keep}
        for name, kw in variants(base).items():
            h = fits.Header()
            for k, v in base.items():
                h[k] = v
            for k, v in kw.items():
                if v is None:
                    h.remove(k, ignore_missing=True)
                else:
                    h[k] = v
            p = tmp / f"{Path(cube).stem}_{name}.fits"
            fits.PrimaryHDU(np.zeros((1, 1, 1), np.float32), header=h).writeto(p, overwrite=True)
            files.append(p)
            labels.append((Path(cube).stem, name))
    with native_driver(None, DRIVER, features="openblas64 qhull tap wcs") as drv:
        outs = drv(("\n".join(map(str, files)) + "\n").encode()).decode().split("\n")
    n_ok = n_listed = 0
    fails = []
    for p, (cube, name), line in zip(files, labels, outs):
        hdr = fits.getheader(p)
        try:
            ref = "OK\t" + WCS(hdr).celestial.to_header(relax=True).tostring()
        except Exception as e:  # noqa: BLE001
            ref = "ERR\t" + f"{type(e).__name__}: {e}".replace("\n", " ")
        if line.startswith("ERR\tUnsupported") and name in LISTED:
            n_listed += 1
            print(f"listed   {cube} {name}: {line[4:]}")
            continue
        if line == ref:
            n_ok += 1
            print(f"same     {cube} {name}: {ref[:3]}")
        else:
            fails.append(name)
            print(f"FAIL     {cube} {name}:\n  py {ref[:400]}\n  rs {line[:400]}")
    for p in files:
        p.unlink()
    tmp.rmdir()
    print(f"celestial_to_header: {n_ok} identical, {n_listed} listed refusals, {len(fails)} failures of {len(files)}")
    if fails:
        raise SystemExit(1)


main()
