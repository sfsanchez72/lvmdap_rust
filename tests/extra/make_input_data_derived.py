"""Derived inputs for load_input_data branches, built from a real SFrame. usage: make_input_data_derived.py SFRAME OUTDIR"""
import sys, numpy as np
from astropy.io import fits
src, S = sys.argv[1], sys.argv[2]
with fits.open(src) as h:
    base = [x.copy() for x in h]
names = [x.name for x in base]
# no LSF extension -> LSF_mean = sigma_gas * ones; load_LVM_rss falls back to its own LSF handling
fits.HDUList([x for x in base if x.name != "LSF"]).writeto(f"{S}/no_lsf.fits", overwrite=True)
# wavelengths in metres -> median(wl) < 1 -> wl * 10e9
m = [x.copy() for x in base]; hf = m[names.index("FLUX")].header
for k in ("CRVAL1", "CDELT1"):
    if k in hf: hf[k] = hf[k] * 1e-10
fits.HDUList(m).writeto(f"{S}/wl_metres.fits", overwrite=True)
# whole fibres unusable (fallback median), partial runs, edge runs, a non-positive error and MASK flags
b = [x.copy() for x in base]
fl = b[names.index("FLUX")].data; iv = b[names.index("IVAR")].data; mk = b[names.index("MASK")].data
fl[2, :] = np.nan; mk[5, :] = 1; iv[8, :] = 0
fl[11, :40] = np.nan; fl[12, -55:] = np.inf; mk[13, 1000:1300] = 1; iv[14, 2000] = -1
fl[:, 600] = np.nan                       # a column bad in every fibre
fits.HDUList(b).writeto(f"{S}/bad_fibres.fits", overwrite=True)
# every fibre unusable -> base_error 1.0 and a zero fallback
z = [x.copy() for x in base]; z[names.index("MASK")].data[:] = 1
fits.HDUList(z).writeto(f"{S}/all_bad.fits", overwrite=True)
