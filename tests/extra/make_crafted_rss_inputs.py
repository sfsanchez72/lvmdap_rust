"""Crafted LVM-Simulator and RSS-format inputs from a binned SFrame, for the --lvmsim / --in_rss branches of
the _dap_yaml copies (no real simulator or RSS-format frame is available).

Both are built from the first N fibres of lvmSFrame-bin-00006109 (real observed spectra), so Python and Rust
read identical bytes:
- lvmsim.fits: PRIMARY (RA/DEC from TESCIRA/TESCIDE), TARGET (FLUX, CRVAL1/CDELT1 of the binned grid), SKY,
  ERR = 1/sqrt(IVAR) (non-finite kept), LSF, and FIBERID (id int64, x/y float32 arcsec offsets from SLITMAP).
- rss.fits: PRIMARY data = FLUX (CRVAL1/CDELT1/NAXIS1), ERR, and PT (id, ra, dec; without a fiberid column, so
  read_RSS_PT builds the text ids '666.<row>').
- rss_nopt.fits (no PT: the bare-except table of int ids), rss_fib.fits (PT with an int64 fiberid column, so the
  ids are int64, and an extra float32 column), mastar.fits (a CATALOGUE extension read by read_MaStar_PT).

Usage: make_crafted_rss_inputs.py SFRAME OUTDIR [N]
"""
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    out.mkdir(parents=True, exist_ok=True)
    f = fits.open(src)
    flux = f["FLUX"].data[:n].astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        err = (1.0 / np.sqrt(f["IVAR"].data[:n])).astype(np.float32)
    sky = f["SKY"].data[:n].astype(np.float32)
    lsf = f["LSF"].data[:n].astype(np.float32)
    wave = f["WAVE"].data
    crval, cdelt = float(wave[0]), 0.5
    sm = f["SLITMAP"].data[:n]
    ra0, dec0 = float(f[0].header["TESCIRA"]), float(f[0].header["TESCIDE"])

    p = fits.PrimaryHDU()
    p.header["RA"] = ra0
    p.header["DEC"] = dec0
    t = fits.ImageHDU(flux, name="TARGET")
    t.header["CRVAL1"] = crval
    t.header["CDELT1"] = cdelt
    x = ((sm["ra"] - ra0) * 3600.0 * np.cos(np.deg2rad(dec0))).astype(np.float32)
    y = ((dec0 - sm["dec"]) * 3600.0).astype(np.float32)
    fib = fits.BinTableHDU.from_columns([fits.Column("id", "K", array=sm["fiberid"].astype(np.int64)),
                                         fits.Column("x", "E", array=x), fits.Column("y", "E", array=y)], name="FIBERID")
    fits.HDUList([p, t, fits.ImageHDU(sky, name="SKY"), fits.ImageHDU(err, name="ERR"), fits.ImageHDU(lsf, name="LSF"),
                  fib]).writeto(out / "lvmsim.fits", overwrite=True)

    p = fits.PrimaryHDU(flux)
    p.header["CRVAL1"] = crval
    p.header["CDELT1"] = cdelt
    pt = fits.BinTableHDU.from_columns([fits.Column("id", "K", array=sm["fiberid"].astype(np.int64)),
                                        fits.Column("ra", "D", array=sm["ra"]), fits.Column("dec", "D", array=sm["dec"])],
                                       name="PT")
    fits.HDUList([p, fits.ImageHDU(err, name="ERR"), pt]).writeto(out / "rss.fits", overwrite=True)
    # rss_nopt.fits: no PT extension (read_MaStar_PT and read_RSS_PT raise; the bare-except table of int ids)
    fits.HDUList([p, fits.ImageHDU(err, name="ERR")]).writeto(out / "rss_nopt.fits", overwrite=True)
    # rss_fib.fits: PT with an int64 fiberid column (read_RSS_PT: id = fiberid) and an extra float32 column
    ptf = fits.BinTableHDU.from_columns([fits.Column("id", "K", array=sm["fiberid"].astype(np.int64)),
                                         fits.Column("ra", "D", array=sm["ra"]), fits.Column("dec", "D", array=sm["dec"]),
                                         fits.Column("fiberid", "K", array=1000 + sm["fiberid"].astype(np.int64)),
                                         fits.Column("x", "E", array=x)], name="PT")
    fits.HDUList([p, fits.ImageHDU(err, name="ERR"), ptf]).writeto(out / "rss_fib.fits", overwrite=True)
    # mastar.fits: a CATALOGUE extension (read_MaStar_PT: ids '666.<ID>', RA/DEC copied, extra columns kept)
    cat = fits.BinTableHDU.from_columns([fits.Column("ID", "K", array=sm["fiberid"].astype(np.int64)),
                                         fits.Column("RA", "D", array=sm["ra"]), fits.Column("DEC", "D", array=sm["dec"]),
                                         fits.Column("FNORM", "E", array=np.ones(len(sm), np.float32))], name="CATALOGUE")
    fits.HDUList([p, fits.ImageHDU(err, name="ERR"), cat]).writeto(out / "mastar.fits", overwrite=True)
    print(out / "lvmsim.fits", out / "rss.fits", out / "rss_nopt.fits", out / "rss_fib.fits", out / "mastar.fits")


if __name__ == "__main__":
    main()
