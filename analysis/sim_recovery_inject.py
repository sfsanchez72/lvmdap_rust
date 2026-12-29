"""Inject-and-recover input for the Rust manuscript (29 Dec 2026).

usage: sim_recovery_inject.py SFRAME MODEL OUT.fits K SEED
Replaces FLUX of a binned SFrame with the fitted model (model_spec + gas_model_best_C01 + gas_model_best_C02) plus
Gaussian noise of K times the frame's own uncertainty, and scales IVAR by 1/K^2. MASK, WAVE, LSF, SKY and SLITMAP
are kept. The fit that produced MODEL is the truth for the refit.
"""
import sys
import numpy as np
from astropy.io import fits

sframe, model, out, k, seed = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), int(sys.argv[5])
with fits.open(model) as m:
    cube = m[0].data.astype(np.float64)
    names = [m[0].header[f"NAME{i}"] for i in range(cube.shape[0])]
truth = sum(np.nan_to_num(cube[names.index(n)]) for n in ("model_spec", "gas_model_best_C01", "gas_model_best_C02"))
with fits.open(sframe) as h:
    flux, ivar = h["FLUX"].data.astype(np.float64), h["IVAR"].data.astype(np.float64)
    if truth.shape != flux.shape:
        raise SystemExit(f"shape mismatch {truth.shape} vs {flux.shape}")
    sigma = np.where(ivar > 0, 1.0 / np.sqrt(np.where(ivar > 0, ivar, 1.0)), 0.0)
    rng = np.random.default_rng(seed)
    noisy = truth + k * sigma * rng.standard_normal(flux.shape)
    bad = ~np.isfinite(flux) | (ivar <= 0)
    h["FLUX"].data = np.where(bad, h["FLUX"].data, noisy).astype(h["FLUX"].data.dtype)
    h["IVAR"].data = np.where(bad, h["IVAR"].data, ivar / k**2).astype(h["IVAR"].data.dtype)
    h[0].header["SIMINJ"] = (f"model+noise K={k:g} seed={seed}", "inject-and-recover input")
    h.writeto(out, overwrite=False)
print(out, "median S/N", float(np.nanmedian(np.abs(truth[~bad]) / (k * sigma[~bad]))))
