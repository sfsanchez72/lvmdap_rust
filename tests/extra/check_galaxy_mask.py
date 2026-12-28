"""Replay of Claude's port of dap_clean_st_mw.galaxy_mask (on the verified multicomp.matched_line_grid).

Inputs are real LVM SFrame frames:
- observed is FLUX; error is 1/sqrt(IVAR); lsf is the LSF HDU; bad is MASK>0 or non-finite;
- stellar is a 51-pixel running median of FLUX (real-shaped continuum), and mw is a small fraction of it;
- residual is (observed - stellar - mw) over the band.
Cases vary the band (5000-5500 / 6000-6400 A / empty), z (0, LMC 0.0009, SMC 0.0005) and half_width
(100, 37, 4, negative -> argmax ValueError). Bands fully masked for some fibres give NaN means. Galaxy flags
and velocities must be identical."""
import sys
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text


def main():
    ref, root = sys.argv[1], sys.argv[2]
    from check_wls import native_driver, reference
    from check_batch8_audit import frames
    g = {"np": np, "C_KMS": 299792.458}
    reference(ref, "lvmdap/component_scan.py", {"matched_line_grid"}, g)
    reference(ref, "lvmdap/_cmdline/dap_clean_st_mw.py", {"galaxy_mask"}, g)
    stream, want = [], []
    ncase = 0
    cov = dict(flag=0, cont_only=0, halpha=0, fibres=0)
    for f in list(map(str, frames(root))):
        with fits.open(f) as h:
            wave = np.asarray(h["WAVE"].data, float); flux = np.asarray(h["FLUX"].data, float)[:24]
            ivar = np.asarray(h["IVAR"].data, float)[:24]; mask = np.asarray(h["MASK"].data)[:24] > 0; lsf = np.asarray(h["LSF"].data, float)[:24]
        with np.errstate(divide="ignore", invalid="ignore"):
            err = np.where(ivar > 0, 1 / np.sqrt(ivar), np.nan)
        from scipy.ndimage import median_filter
        stellar = median_filter(np.nan_to_num(flux), size=(1, 51), mode="nearest")
        mw = 0.02 * stellar
        bad = mask | ~np.isfinite(flux)
        bad[3, (wave > 5000) & (wave < 5500)] = True
        for band_lo, band_hi, z, hw in ((5000, 5500, 0.0009, 100.0), (6000, 6400, 0.0, 37.0), (5000, 5500, 0.0005, 4.0), (1, 2, 0.0009, 100.0),
                                        (6000, 6400, 0.0009, -12.0)):
            band = (wave > band_lo) & (wave < band_hi)
            residual = (flux - stellar - mw)[:, band]
            try:
                with np.errstate(all="ignore"):
                    gm, hv = g["galaxy_mask"](wave, flux, stellar, residual, mw, err, bad, lsf, band, z, hw)
                want += [1, len(gm)] + list(gm.astype(float)) + list(hv)
                cov["fibres"] += len(gm); cov["flag"] += int(gm.sum()); cov["halpha"] += int(np.isfinite(hv).sum())
                cov["cont_only"] += int((gm & ~np.isfinite(hv)).sum())
            except ValueError as e:
                want += [2] + text(f"ValueError: {e}")
            n, nw = flux.shape
            stream += [nw, n, z, hw] + list(wave) + list(flux.ravel()) + list(stellar.ravel()) + [residual.size] + list(residual.ravel()) + list(mw.ravel()) \
                + list(err.ravel()) + list(bad.ravel().astype(float)) + list(lsf.ravel()) + list(band.astype(float))
            ncase += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    if got.size != want.size or not np.array_equal(got, want, equal_nan=True):
        k = np.flatnonzero(~((got[:min(got.size, want.size)] == want[:min(got.size, want.size)]) | (np.isnan(got[:min(got.size, want.size)]) & np.isnan(want[:min(got.size, want.size)]))))
        print("mismatch", got.size, want.size, k[:6]); sys.exit(1)
    print(f"galaxy_mask: {ncase} calls on 4 real SFrame frames x 24 fibres (band/z/half_width variants, empty band, argmax ValueError): flags and Halpha velocities identical; coverage {cov}")
    assert cov["halpha"] and cov["cont_only"] and cov["flag"] < cov["fibres"]


DRIVER = r"""
use std::io::{Read, Write};
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    let mut take = |i: &mut usize, k: usize| { let s = v[*i..*i + k].to_vec(); *i += k; s };
    while i < v.len() {
        let nw = v[i] as usize; let n = v[i + 1] as usize; let z = v[i + 2]; let hw = v[i + 3]; i += 4;
        let wave = take(&mut i, nw); let obs = take(&mut i, n * nw); let st = take(&mut i, n * nw);
        let nr = v[i] as usize; i += 1; let res = take(&mut i, nr);
        let mw = take(&mut i, n * nw); let err = take(&mut i, n * nw);
        let bad: Vec<bool> = take(&mut i, n * nw).iter().map(|&x| x != 0.0).collect();
        let lsf = take(&mut i, n * nw);
        let band: Vec<bool> = take(&mut i, nw).iter().map(|&x| x != 0.0).collect();
        match lvmdap_rs::clean_st_mw::galaxy_mask(&wave, &obs, &st, &res, &mw, &err, &bad, &lsf, &band, z, hw) {
            Ok((g, h)) => { o.push(1.0); o.push(g.len() as f64); o.extend(g.iter().map(|&x| x as u8 as f64)); o.extend(h); }
            Err(e) => { o.push(2.0); o.push(e.len() as f64); o.extend(e.bytes().map(|x| x as f64)); }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
