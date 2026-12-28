"""Replay scipy 1.17 RBFInterpolator (thin-plate spline, NumPy backend, neighbors=None) against src/rbf_interp.rs.

Inputs are real: fibre positions (SLITMAP ra/dec of the science fibres) and per-fibre median fluxes of the four binned
SFrames. Each case fits on a subset of fibres and evaluates on all of them, as dap_core.propagate_stellar_field_errors
(identity right-hand side) and dap_tools.interp2d_scattered (one value column) do.

Paths: identity and one-column `d`, scalar and per-point smoothing, a single target row, 1x1 output, the chunked
evaluation (more targets than one chunk), degree None/-1/0/2, a 3-D `d`, duplicate points (singular), collinear points
with degree 1 (singular, monomial rank text), too few points, a bad `d` length, a bad `x` width, and a non-TPS kernel
(refused by Rust).
Compared bit for bit: every output value, or the exception type and message.
Usage: check_rbf_interp.py REF BIN_ROOT
"""
import struct
import sys
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.interpolate import RBFInterpolator

from check_wls import native_driver

FRAMES = ("3489", "6101", "6109", "9379")
KERNELS = ["thin_plate_spline", "gaussian"]

RUST = r"""
use std::io::Read;
use lvmdap_rs::rbf_interp::*;
fn main() {
    let mut data = Vec::new();
    std::io::stdin().read_to_end(&mut data).unwrap();
    let v: Vec<f64> = data.chunks_exact(8).map(|b| f64::from_ne_bytes(b.try_into().unwrap())).collect();
    let mut p = 0usize;
    let mut take = |n: usize| -> Vec<f64> { let s = v[p..p + n].to_vec(); p += n; s };
    let mut out: Vec<f64> = Vec::new();
    let ncase = take(1)[0] as usize;
    for _ in 0..ncase {
        let h = take(9);
        let (ny, ndim, nd, drows, nx, xdim) = (h[0] as usize, h[1] as usize, h[2] as usize, h[3] as usize, h[4] as usize, h[5] as usize);
        let smode = h[6] as i64; let degc = h[7]; let kern = h[8] as usize;
        let y = take(ny * ndim); let d = take(drows * nd); let x = take(nx * xdim);
        let sm = if smode == 0 { Smoothing::Scalar(take(1)[0]) } else { Smoothing::PerPoint(take(ny)) };
        let degree = if degc.is_nan() { None } else { Some(degc as i64) };
        let kernel = ["thin_plate_spline", "gaussian"][kern];
        let r = Rbf::new(&y, ny, ndim, &d, drows, &sm, kernel, None, degree, None).and_then(|f| f.call(&x, nx, xdim));
        match r {
            Ok(o) => { out.push(0.0); out.push(o.len() as f64); out.extend(o); }
            Err(RbfError::Unsupported(m)) => { eprintln!("refused: {m}"); out.push(3.0); out.push(0.0); }
            Err(e) => {
                let (code, m) = match e { RbfError::Value(m) => (1.0, m), RbfError::LinAlg(m) => (2.0, m), _ => unreachable!() };
                out.push(code); out.push(m.len() as f64); out.extend(m.bytes().map(|b| b as f64));
            }
        }
    }
    std::fs::write(std::env::var("OUT_BIN").unwrap(), out.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""


def frame_data(root, expnum):
    path = next(Path(root).rglob(f"lvmSFrame-bin-*{expnum}.fits"))
    with fits.open(path) as h:
        slit = h["SLITMAP"].data
        flux = np.asarray(h["FLUX"].data, float)
    sci = np.asarray(slit["targettype"]).astype(str) == "science"
    xy = np.column_stack((np.asarray(slit["ra"], float), np.asarray(slit["dec"], float)))[sci]
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med = np.nanmedian(flux[sci], axis=1)
    ok = np.all(np.isfinite(xy), axis=1) & np.isfinite(med)
    return xy[ok], med[ok]


def main():
    root = sys.argv[2]
    cases = []  # (y, d, x, smoothing, degree, kernel)
    rng = np.random.default_rng(20261224)
    for e in FRAMES:
        xy, med = frame_data(root, e)
        n = len(xy)
        src = np.sort(rng.choice(n, size=min(40, n), replace=False))
        y = xy[src]
        cases.append((y, np.eye(len(y)), xy, 0.0, None, 0))                      # identity d, all targets
        cases.append((y, med[src], xy, 0.0, None, 0))                            # one column
        cases.append((y, med[src], xy, 0.1, None, 0))                            # scalar smoothing
        cases.append((y, np.column_stack((med[src], 2 * med[src])), xy[:1], 0.0, None, 0))  # single row
        cases.append((y, med[src], xy[3:4], 0.0, None, 0))                        # 1x1 output
    xy, med = frame_data(root, "6109")
    y, dv = xy[:30], med[:30]
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 160), np.linspace(lo[1], hi[1], 160))
    grid = np.column_stack((gx.ravel(), gy.ravel()))                                # 25600 rows > one chunk
    cases.append((y, dv, grid, 0.0, None, 0))
    cases.append((y, np.column_stack((dv, dv ** 0.5)), grid, 0.0, None, 0))
    cases.append((y, dv, xy, np.abs(dv) * 1e-3, None, 0))                          # per-point smoothing
    for deg in (-1, 0, 2):
        cases.append((y, dv, xy, 0.0, deg, 0))
    cases.append((y, np.stack((np.eye(30), 2 * np.eye(30)), axis=2), xy[:7], 0.0, None, 0))  # 3-D d
    cases.append((np.vstack((y, y[:1])), np.r_[dv, dv[:1]], xy, 0.0, None, 0))      # duplicate point
    line = np.column_stack((xy[:10, 0], 2.0 * xy[:10, 0]))
    cases.append((line, dv[:10], xy, 0.0, None, 0))                                 # collinear
    flat = np.column_stack((xy[:10, 0], np.full(10, xy[0, 1])))
    cases.append((flat, dv[:10], xy, 0.0, None, 0))                                 # one declination: monomial rank 2/3
    cases.append((y[:2], dv[:2], xy, 0.0, None, 0))                                 # too few points
    cases.append((y, dv[:29], xy, 0.0, None, 0))                                    # bad d length
    cases.append((y, dv, np.column_stack((xy, xy[:, :1])), 0.0, None, 0))          # bad x width
    cases.append((y, dv, xy, 0.0, None, 1))                                         # gaussian (refused)

    want, blob = [], [float(len(cases))]
    for y, d, x, sm, deg, kern in cases:
        d = np.asarray(d, float)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                kw = {} if deg is None else {"degree": deg}
                if kern == 1:
                    kw["epsilon"] = 1.0
                f = RBFInterpolator(y, d, kernel=KERNELS[kern], smoothing=sm, **kw)
                o = np.asarray(f(x), float).ravel()
            want.append(("ok", o))
        except Exception as ex:
            want.append((type(ex).__name__, str(ex)))
        d2 = d.reshape(d.shape[0], -1)
        smode = 0 if np.ndim(sm) == 0 else 1
        blob += [len(y), y.shape[1], d2.shape[1], d2.shape[0], len(x), x.shape[1], smode,
                 float("nan") if deg is None else deg, kern]
        blob += list(np.ravel(y)) + list(np.ravel(d2)) + list(np.ravel(x))
        blob += [float(sm)] if smode == 0 else list(np.asarray(sm, float))

    import os, tempfile
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["OUT_BIN"] = str(Path(tmp) / "out.bin")
        with native_driver(None, RUST) as run:
            run(struct.pack(f"{len(blob)}d", *blob))
        got = np.fromfile(Path(tmp) / "out.bin")
    q, bad, refused, nvals, kinds = 0, 0, 0, 0, {}
    for i, (kind, val) in enumerate(want):
        code, n = got[q], int(got[q + 1]); body = got[q + 2:q + 2 + n]; q += 2 + n
        if code == 3.0:
            refused += 1
            print(f"case {i}: refused by Rust (reference {kind})")
            continue
        if kind == "ok":
            same = code == 0.0 and body.size == val.size and np.array_equal(body.view(np.int64), val.view(np.int64))
            nvals += val.size
        else:
            msg = bytes(int(b) for b in body).decode()
            pyc = {"ValueError": 1.0, "LinAlgError": 2.0}.get(kind)
            same = code == pyc and msg == val
            if not same:
                print(f"   py {kind}: {val}\n   rs {code}: {msg}")
        kinds[kind] = kinds.get(kind, 0) + 1
        if not same:
            bad += 1
            if kind == "ok" and code == 0.0 and body.size == val.size:
                k = int(np.argmax(body.view(np.int64) != val.view(np.int64)))
                print(f"case {i}: MISMATCH at {k}: py {val[k]!r} rs {body[k]!r} max|diff| {np.max(np.abs(body - val))}")
            else:
                print(f"case {i}: MISMATCH ({kind})")
    print(f"RBFInterpolator (thin-plate): {len(cases)} cases ({kinds}), {nvals} values "
          f"{'identical' if bad == 0 else 'DIFFER'}; {refused} refused; {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
