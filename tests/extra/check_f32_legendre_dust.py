#!/usr/bin/env python3
"""Replay of the float32 paths that gen_output_model._main takes on an lvmSFrame:

- `dap_tools.fit_legendre_polynomial(wave, smooth, n_leg)` with float32 `wave` (the WAVE HDU) and float32 `smooth`
  (`median_filter` of a float32 residual row);
- `dust.spec_apply_dust(wave, flux, AV, R_V=3.1, extlaw='CCM')` with float32 `wave` and float64 `flux`.

Inputs: the four binned SFrames (WAVE, FLUX rows) with smooth sizes 21 and 51, degrees 0, 1, 5, 11 and 51, NaN rows,
and AV values including 0 and negatives. Every output is compared bit for bit (NaN payload-insensitive), and
LinAlgError/ValueError texts must match.

usage: python3 check_f32_legendre_dust.py REF BIN_ROOT
"""
import glob
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import mpl_stub  # noqa: E402
from check_wls import native_driver  # noqa: E402

DRIVER = r"""
use std::io::{Read, Write};
fn rd<T: Copy>(d: &[u8], p: &mut usize, n: usize, f: fn([u8; 4]) -> T) -> Vec<T> {
    let v = (0..n).map(|i| f(d[*p + 4 * i..*p + 4 * i + 4].try_into().unwrap())).collect(); *p += 4 * n; v
}
fn main() {
    let mut d = Vec::new();
    std::io::stdin().read_to_end(&mut d).unwrap();
    let mut out = std::io::stdout().lock();
    let mut p = 0usize;
    let u = |d: &[u8], p: &mut usize| { let v = u32::from_le_bytes(d[*p..*p + 4].try_into().unwrap()); *p += 4; v as usize };
    let ncase = u(&d, &mut p);
    for _ in 0..ncase {
        let kind = u(&d, &mut p);
        let n = u(&d, &mut p);
        let w = rd(&d, &mut p, n, f32::from_le_bytes);
        if kind == 0 {
            let deg = u(&d, &mut p) as i64;
            let y = rd(&d, &mut p, n, f32::from_le_bytes);
            match lvmdap_rs::dap_tools_rsp::fit_legendre_polynomial_f32(&w, &y, deg) {
                Ok(v) => { out.write_all(b"O").unwrap(); for x in v { out.write_all(&x.to_le_bytes()).unwrap(); } }
                Err(e) => { out.write_all(b"E").unwrap(); out.write_all(&(e.len() as u32).to_le_bytes()).unwrap(); out.write_all(e.as_bytes()).unwrap(); }
            }
        } else {
            let av = f64::from_le_bytes(d[p..p + 8].try_into().unwrap()); p += 8;
            let f: Vec<f64> = (0..n).map(|i| f64::from_le_bytes(d[p + 8 * i..p + 8 * i + 8].try_into().unwrap())).collect(); p += 8 * n;
            let v = lvmdap_rs::pyfit3d_stats::spec_apply_dust_ccm_f32(&w, &f, av, 3.1).unwrap();
            out.write_all(b"O").unwrap(); for x in v { out.write_all(&x.to_le_bytes()).unwrap(); }
        }
    }
}
"""


def main():
    ref, root = sys.argv[1], sys.argv[2]
    mpl_stub.install()
    sys.path.insert(0, ref)
    from astropy.io import fits
    from scipy.ndimage import median_filter
    from lvmdap.dap_tools import fit_legendre_polynomial
    from lvmdap.pyFIT3D.modelling.dust import spec_apply_dust

    frames = sorted(glob.glob(f"{root}/*/*/*/lvmSFrame-bin-*.fits"))
    assert len(frames) == 4, frames
    cases, want = [], []
    for f in frames:
        with fits.open(f) as h:
            wave, flux = h["WAVE"].data, h["FLUX"].data
        wave = np.asarray(wave)
        assert wave.dtype.kind == "f" and wave.dtype.itemsize == 4
        rows = [0, flux.shape[0] // 2, flux.shape[0] - 1]
        for r in rows:
            res = np.asarray(flux[r], dtype=np.float32) - np.float32(np.nanmedian(flux[r]))
            for size in (21, 51):
                smooth = median_filter(res, size=size)
                for deg in (0, 1, 5, 11, 51):
                    cases.append((0, wave, deg, smooth))
        nanrow = np.asarray(flux[0], dtype=np.float32).copy(); nanrow[100:140] = np.nan
        cases.append((0, wave, 11, median_filter(nanrow, size=21)))
        cases.append((0, wave, 11, np.full(wave.size, np.nan, dtype=np.float32)))
        for av in (0.0, 0.37, 1.25, 3.0, -0.2):
            model = np.asarray(flux[1], dtype=np.float64) * 1e-16 + 1.0
            cases.append((1, wave, av, model))
    payload = [struct.pack("<I", len(cases))]
    for kind, w, a, y in cases:
        payload.append(struct.pack("<II", kind, w.size) + w.astype("<f4").tobytes())
        if kind == 0:
            payload.append(struct.pack("<I", a) + y.astype("<f4").tobytes())
            try:
                want.append(("O", np.asarray(fit_legendre_polynomial(w, y, a), dtype=np.float64)))
            except Exception as e:  # noqa: BLE001
                want.append(("E", f"{type(e).__name__}: {e}"))
        else:
            payload.append(struct.pack("<d", a) + y.astype("<f8").tobytes())
            want.append(("O", np.asarray(spec_apply_dust(w, y, a, R_V=3.1, extlaw="CCM"), dtype=np.float64)))
    with native_driver(None, DRIVER) as drv:
        out = drv(b"".join(payload))
    p, bad, nval = 0, 0, 0
    for (kind, w, a, y), (tag, wv) in zip(cases, want):
        t = out[p:p + 1].decode(); p += 1
        if t == "O":
            got = np.frombuffer(out[p:p + 8 * w.size], dtype="<f8"); p += 8 * w.size
            ok = tag == "O" and np.array_equal(got.view(np.uint64)[~np.isnan(got)], wv.view(np.uint64)[~np.isnan(wv)]) \
                and np.array_equal(np.isnan(got), np.isnan(wv))
            nval += w.size
        else:
            n = struct.unpack("<I", out[p:p + 4])[0]; msg = out[p + 4:p + 4 + n].decode(); p += 4 + n
            ok = tag == "E" and msg == wv
        if not ok:
            bad += 1
            if bad <= 3:
                print("MISMATCH", "legendre" if kind == 0 else "dust", w.size, a, tag)
    assert p == len(out)
    nl = sum(c[0] == 0 for c in cases)
    print(f"fit_legendre_polynomial (float32): {nl} calls, spec_apply_dust CCM (float32 wave): {len(cases) - nl} calls; "
          f"{nval} values; {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
