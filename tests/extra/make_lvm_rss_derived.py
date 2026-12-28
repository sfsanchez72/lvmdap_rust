"""Derived branch-coverage inputs for load_LVM_rss's fallback error, built from a real SFrame. usage: make_lvm_rss_derived.py SFRAME OUTDIR"""
import sys, numpy as np
from astropy.io import fits
src, S = sys.argv[1], sys.argv[2]
with fits.open(src) as h:
    keep = [x.copy() for x in h if x.name != "IVAR"]
    ivar = h["IVAR"].data.astype(np.float32)
fits.HDUList(keep).writeto(f"{S}/sframe_noivar.fits", overwrite=True)
with np.errstate(divide="ignore"):
    err = fits.ImageHDU((1 / np.sqrt(ivar)).astype(np.float32), name="ERR")
fits.HDUList(keep[:2] + [err] + keep[2:]).writeto(f"{S}/sframe_err_only.fits", overwrite=True)
nan = [x.copy() for x in keep]
f = nan[[x.name for x in nan].index("FLUX")].data
f[4, 300:420] = np.nan; f[7, ::17] = np.nan; f[20, :] = np.nan
fits.HDUList(nan).writeto(f"{S}/sframe_noivar_nan.fits", overwrite=True)
