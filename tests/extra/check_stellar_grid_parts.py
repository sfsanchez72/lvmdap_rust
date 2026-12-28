"""Replay of Claude's port of lvmdap.stellar_grid._spline_basis, _shape_chi2 and _quadratic_2d on real data.

Inputs are built as fit_stellar_kinematics_grid.grid_pass builds them: LVM SFrame fibres (1.4.0-alpha-bin) in
the 4800-5400 A rest window, a real DESI RSP template (desi-d48ts-obs-cl-4), with dust, Gaussian broadening and
interpolation onto x/(1+z) over sigma x z grids. Both the multi-model branch (dgemm) and the single-model branch
(gemv) are exercised. _quadratic_2d is evaluated at the chi_red minimum and at every other cell, which includes
edge slices (Python negative/clipped slices: LinAlgError or None), cells with non-finite neighbours and
non-convex cells. Bit for bit, including the exception class."""
import os
import sys
from pathlib import Path
import numpy as np
from astropy.io import fits
from scipy.ndimage import gaussian_filter1d
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver
import check_batch8_audit as B

TEMPLATE = "/storage/LVM/lvmdap/desi_templates/desi-d48ts-obs-cl-4.fits"


def main():
    ref, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    import lvmdap.stellar_grid as G
    from lvmdap.pyFIT3D.modelling.dust import spec_apply_dust
    from lvmdap.stellar_nnls import SIGMA_REFERENCE, C_KMS
    with fits.open(TEMPLATE) as h:
        hd = h[0].header
        tw0 = hd["CRVAL1"] + hd["CDELT1"] * (np.arange(hd["NAXIS1"]) + 1 - hd["CRPIX1"])
        tflux = np.asarray(h[0].data, dtype=float)
    inp, want, nshape, nquad = [], [], 0, 0
    outcome = {'None': 0, 'refined': 0, 'LinAlgError': 0, 'ValueError': 0}
    w0, w1 = 4800.0, 5400.0
    for fi, fr in enumerate(B.frames(root)):
        with fits.open(fr) as h:
            wl = np.asarray(h["WAVE"].data, dtype=float)
            flux = np.asarray(h["FLUX"].data, dtype=float)
            ivar = np.asarray(h["IVAR"].data, dtype=float)
            mask = np.asarray(h["MASK"].data) > 0
        with np.errstate(divide="ignore"):
            eflux = np.where(ivar > 0, 1 / np.sqrt(ivar), np.nan)
        fibres = [k for k in range(flux.shape[0]) if np.isfinite(flux[k]).sum() > 1000][:: max(1, flux.shape[0] // 4)][:4]
        for fib in fibres:
            z0 = 0.001 * (fib % 5)
            for case, (zr, sr, ti, dw) in enumerate([((z0 - 0.002, z0 + 0.002), (20.0, 200.0), fib % 4, 5.0),
                                                     ((z0, z0), (10.0, 150.0), (fib + 1) % 4, 7.5),
                                                     ((z0 - 0.001, z0 + 0.001), (60.0, 60.0), (fib + 2) % 4, 3.0)]):
                f, e = flux[fib], eflux[fib]
                bad = mask[fib] | ~np.isfinite(f) | ~np.isfinite(e) | ~(e > 0)
                use = (wl >= w0 * (1 + z0)) & (wl <= w1 * (1 + z0)) & ~bad
                if use.sum() < 20:
                    continue
                tf = tflux[ti]
                keep = (tw0 > w0 / (1 + max(zr[1] - z0, 0)) - 60) & (tw0 < w1 * (1 + max(zr[1] - z0, 0)) + 60) & np.isfinite(tf)
                tw, tfk = tw0[keep], tf[keep]
                dtw = float(np.median(np.diff(tw)))
                uni = np.arange(tw[0], tw[-1], dtw)
                tfk = spec_apply_dust(uni, np.interp(uni, tw, tfk), 0.3 * case)
                tfk = tfk / np.nanmedian(np.abs(tfk))
                z_grid = np.linspace(zr[0], zr[1], max(3, int(round((zr[1] - zr[0]) * C_KMS / 25.0)) + 1)) if zr[1] > zr[0] else np.array([zr[0]])
                s_grid = np.linspace(sr[0], sr[1], max(3, int(round((sr[1] - sr[0]) / 25.0)) + 1)) if sr[1] > sr[0] else np.array([sr[0]])
                x, ff, ee = wl[use], f[use], e[use]
                basis = G._spline_basis(x, dw)
                products = [basis[:, :basis.shape[1] - d] * basis[:, d:] for d in range(G._DEGREE + 1)]
                chi = np.empty((s_grid.size, z_grid.size))
                inp += [1.0, float(x.size), dw] + list(x) + list(ff) + list(ee)
                want += [float(basis.shape[1])] + list(basis.ravel())
                inp += [float(s_grid.size), float(z_grid.size)]
                for i, sg in enumerate(s_grid):
                    px = sg * SIGMA_REFERENCE / C_KMS / dtw
                    bb = gaussian_filter1d(tfk, px, mode="nearest") if px > 0 else tfk.copy()
                    models = np.array([np.interp(x / (1 + z), uni, bb) for z in z_grid])
                    chi[i] = G._shape_chi2(models, ff, ee, basis, products)
                    inp += list(models.ravel())
                    want += list(chi[i])
                    nshape += 1
                n_dof = max(1, use.sum() - basis.shape[1] - 2)
                chi_red = chi / n_dof
                if case == 0 and fib % 2 == 0:
                    chi_red[0, 1] = np.nan  # a non-finite neighbour near the edge
                hz = z_grid[1] - z_grid[0] if z_grid.size > 1 else 0.
                hs = s_grid[1] - s_grid[0] if s_grid.size > 1 else 0.
                imin = np.unravel_index(int(np.nanargmin(chi_red)), chi_red.shape)
                cells = [imin] + [(a, b) for a in range(s_grid.size) for b in range(z_grid.size)]
                for (a, b) in cells:
                    inp += [2.0, float(s_grid.size), float(z_grid.size)] + list(chi_red.ravel()) + [float(a), float(b), float(hz), float(hs)]
                    try:
                        r = G._quadratic_2d(chi_red, a, b, hz, hs)
                        want += [0.0] if r is None else [1.0, float(r[0]), float(r[1])] + list(np.asarray(r[2]).ravel())
                        outcome['None' if r is None else 'refined'] += 1
                    except np.linalg.LinAlgError:
                        want.append(2.0); outcome['LinAlgError'] += 1
                    except ValueError:
                        want.append(3.0); outcome['ValueError'] += 1
                    nquad += 1
    with native_driver(None, DRIVER) as run:
        got = np.frombuffer(run(np.asarray(inp, float).tobytes()), dtype=float)
    want = np.asarray(want, float)
    if got.size != want.size or (got.view("u8") != want.view("u8")).any():
        d = np.flatnonzero(got.view("u8") != want.view("u8")) if got.size == want.size else []
        print(f"mismatch: sizes {got.size}/{want.size}, {len(d)} words; first {[(int(i), got[i], want[i]) for i in d[:4]]}")
        sys.exit(1)
    print(f"stellar_grid parts: _spline_basis + _shape_chi2 on {nshape} sigma rows (real LVM fibres x DESI RSP template), "
          f"_quadratic_2d on {nquad} cells {outcome}: {want.size} values bit-exact")
    if nshape == 0 or nquad == 0 or want.size == 0:
        # An empty run (no frames under the root, or nothing compared) is a failure, not a pass.
        raise SystemExit(f"FAIL: empty replay ({len(B.frames(root))} frames under {root}); nothing was compared")


DRIVER = r"""
use lvmdap_rs::stellar_grid::*; use std::io::{Read, Write};
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut p = 0usize; let mut o: Vec<f64> = Vec::new();
    while p < v.len() {
        let kind = v[p] as i64; p += 1;
        if kind == 1 {
            let n = v[p] as usize; let dw = v[p + 1]; p += 2;
            let x = v[p..p + n].to_vec(); p += n; let f = v[p..p + n].to_vec(); p += n; let e = v[p..p + n].to_vec(); p += n;
            let (basis, nb) = spline_basis(&x, dw).unwrap();
            o.push(nb as f64); o.extend(basis.iter());
            let prods = band_products(&basis, n, nb);
            let ns = v[p] as usize; let nz = v[p + 1] as usize; p += 2;
            for _ in 0..ns {
                let models = v[p..p + nz * n].to_vec(); p += nz * n;
                o.extend(shape_chi2(&models, nz, &f, &e, &basis, nb, &prods).unwrap());
            }
        } else {
            let ns = v[p] as usize; let nz = v[p + 1] as usize; p += 2;
            let chi = v[p..p + ns * nz].to_vec(); p += ns * nz;
            let (i, j, hz, hs) = (v[p] as i64, v[p + 1] as i64, v[p + 2], v[p + 3]); p += 4;
            match quadratic_2d(&chi, ns, nz, i, j, hz, hs) {
                Ok(None) => o.push(0.0),
                Ok(Some((dz, ds, h))) => { o.extend([1.0, dz, ds]); o.extend(h); }
                Err(GridError::LinAlg(_)) => o.push(2.0),
                Err(GridError::Value(_)) => o.push(3.0),
            }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
