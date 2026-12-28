"""Derived branch-coverage inputs for load_in_rss, built from the real IC342 RSS. usage: make_in_rss_derived.py IC342_DIR OUTDIR"""
import sys, numpy as np
from astropy.io import fits
ic, S = sys.argv[1], sys.argv[2]
f = fits.open(f"{ic}/IC342.RSS.fits.gz"); e = fits.getdata(f"{ic}/eIC342.RSS.fits.gz")
h = f[0].header; d = f[0].data
lsf = np.full(d.shape, 2.5, np.float32); lsf[:, ::7] = 2.7
m = (~np.isfinite(d)).astype(np.uint8); m[5:9, 100:200] = 1
fits.HDUList([fits.PrimaryHDU(d.astype(np.float32), h), fits.ImageHDU(e.astype(np.float32), name="ERR"),
              fits.ImageHDU(lsf, name="LSF"), fits.ImageHDU(m, name="MASK")]).writeto(f"{S}/ic342_f32_err.fits", overwrite=True)
d32 = d.astype(np.float32).copy(); d32[3, 50:120] = np.nan; d32[10, ::13] = np.nan
fits.PrimaryHDU(d32, h).writeto(f"{S}/ic342_f32_noerr.fits", overwrite=True)
fits.HDUList([fits.PrimaryHDU(d, h), fits.ImageHDU(e, name="ERROR"), fits.ImageHDU(2 * e, name="ERR")]).writeto(f"{S}/ic342_both.fits", overwrite=True)
fits.HDUList([fits.PrimaryHDU(d, h), fits.ImageHDU(lsf[:, :100], name="LSF")]).writeto(f"{S}/ic342_badlsf.fits", overwrite=True)
