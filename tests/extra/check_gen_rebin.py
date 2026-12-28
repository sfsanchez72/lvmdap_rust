"""Replay of Claude's port of pyFIT3D tools.gen_rebin and tools.gen_frac_radius (np.histogram array-bins path with
NumPy 2.3.5 AVX2 argsort tie order + sequential cumsum; scipy interp1d linear -> np.interp + bounds errors).

Real data: the 4 SFrame frames supply (i) per-fibre integrated flux with radii from SLITMAP xpmm/ypmm (hexagonal rings
-> many tied radii), (ii) a 30-fibre x 4000-pixel flux block whose positions repeat the fibre radius per pixel
(120000 values, 2 histogram blocks, massive ties), plus NaN fluxes/radii from the frames. Error paths: decreasing bins,
weight length mismatch, empty r, NaN r_max, infinite r_max, too-short bins, interp1d bounds above/below.
All outputs (f64 bit patterns, NaN bit-agnostic) and error texts must be identical."""
import sys
from pathlib import Path
import numpy as np
from astropy.io import fits
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text


def main():
    ref, root = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    from lvmdap.pyFIT3D.common import tools
    from check_wls import native_driver
    from check_batch8_audit import frames
    stream, want, ops = [], [], []
    rng = np.random.default_rng(1223)

    def run(op, py, *rs):
        try:
            with np.errstate(all="ignore"):
                out = py()
            out = np.atleast_1d(np.asarray(out, float))
            want.extend([1, out.size] + list(out))
        except ValueError as e:
            want.extend([2] + text(f"ValueError: {e}"))
        stream.append(op)
        for v in rs:
            if isinstance(v, np.ndarray):
                stream.extend([v.size] + list(v.astype(float)))
            else:
                stream.append(v)
        ops.append(op)

    def rebin(a, e, b, mean):
        run(0, lambda: tools.gen_rebin(a, e, b, mean=mean), np.ravel(a), np.ravel(e), np.asarray(b, float), float(mean))

    def frac32(X, r, r_max, f):
        X = np.asarray(X, np.float32)
        run(2, lambda: tools.gen_frac_radius(X, r, r_max=r_max, frac=f), np.ravel(X).astype(float), np.ravel(r), np.nan if r_max is None else float(r_max),
            float(r_max is None), f)

    def frac(X, r, r_max, f):
        run(1, lambda: tools.gen_frac_radius(X, r, r_max=r_max, frac=f), np.ravel(X), np.ravel(r), np.nan if r_max is None else float(r_max),
            float(r_max is None), f)

    for path in frames(root):
        with fits.open(path) as h:
            flux = np.asarray(h["FLUX"].data, float); sm = h["SLITMAP"].data
            x, y = np.asarray(sm["xpmm"], float), np.asarray(sm["ypmm"], float)
        sci = np.flatnonzero(np.isfinite(x) & np.isfinite(y))
        x0, y0 = np.median(x[sci]), np.median(y[sci])
        r = np.hypot(x - x0, y - y0)
        rs = r / (np.nanmax(r) / 30.0)
        X = np.nansum(flux, axis=1)
        Xn = X.copy(); Xn[::17] = np.nan
        for rr, XX in ((rs, np.abs(X)), (np.round(rs, 1), np.abs(X)), (rs, X), (np.floor(rs), np.abs(X))):
            for rmax in (None, 30, 12.5, 7):
                for f in (0.5, 0.9, 0.05):
                    frac(XX, rr, rmax, f)
        frac(Xn, rs, None, 0.5); frac(np.abs(X), np.where(np.arange(r.size) % 23 == 0, np.nan, rs), 30, 0.5)
        frac(np.abs(X), rs, 0.5, 0.5); frac(np.abs(X), rs, 1.5, 0.5); frac(np.abs(X), rs, 2.0, 1.0); frac(np.abs(X), rs, -3, 0.5)
        frac(np.abs(X), np.where(np.arange(r.size) == 5, np.nan, rs), None, 0.5); frac(np.abs(X), rs, np.inf, 0.5)
        frac(np.abs(X), np.array([]), None, 0.5); frac(np.abs(X), rs, 30, 1.5); frac(np.abs(X), rs, 30, 0.0)
        for b in (np.arange(0, 31, 1.0), np.array([0, 0.7, 0.7, 3.3, 9.1, 9.1, 30.5]), np.array([5.0]), np.array([]), np.array([0, 3, 2.0]),
                  np.sort(rng.uniform(-1, 33, 12))):
            for mean in (True, False):
                rebin(X, rs, b, mean); rebin(Xn, np.round(rs, 1), b, mean)
        rebin(X[:-1], rs, np.arange(0, 31, 1.0), True)
        blk = flux[sci[:30], 2000:6000]
        e = np.repeat(np.round(rs[sci[:30]], 2), 4000).reshape(blk.shape)
        rebin(blk, e, np.arange(0, 31, 1.0), True); rebin(blk, e, np.arange(0, 31, 1.0), False)
        frac(np.nan_to_num(np.abs(blk)), e, None, 0.5)
        # float32 X (float32 maps): float32 histogram/cumsum, float32 frac*max, interp1d._call_linear
        for rr, XX in ((rs, np.abs(X)), (np.round(rs, 1), np.abs(X)), (rs, X), (np.floor(rs), np.abs(X))):
            for rmax in (None, 30, 12.5, 1.5):
                for f in (0.5, 0.9, 0.05, 0.3333333333333333):
                    frac32(XX, rr, rmax, f)
        frac32(Xn, rs, None, 0.5); frac32(np.abs(X), rs, 30, 1.5); frac32(np.abs(X), rs, 30, 0.0); frac32(np.abs(X), np.array([]), None, 0.5)
        frac32(np.abs(X), rs, 2.0, 1.0); frac32(np.abs(X), rs, 2.0, 0.5); frac32(np.abs(X), rs, 0.5, 0.5); frac32(np.abs(X), rs, np.nan, 0.5)
        frac32(np.nan_to_num(np.abs(blk)), e, None, 0.5)
    with native_driver(None, DRIVER) as runner:
        got = np.frombuffer(runner(np.asarray(stream, float).tobytes()), float)
    want = np.asarray(want, float)
    n = min(got.size, want.size)
    bad = np.flatnonzero(~((got[:n].view(np.uint64) == want[:n].view(np.uint64)) | (np.isnan(got[:n]) & np.isnan(want[:n]))))
    if got.size != want.size or bad.size:
        for a in (want, got):
            i = 0
            while True:
                tag, n2 = a[i], int(a[i + 1])
                if i + 2 + (n2 if tag == 1 else n2) > bad[0]:
                    print(tag, bytes(int(x) for x in a[i + 2:i + 2 + n2]).decode() if tag == 2 else a[i + 2:i + 2 + n2]); break
                i += 2 + n2
        print("mismatch", got.size, want.size, bad[:8], got[bad[:4]], want[bad[:4]]); sys.exit(1)
    print(f"gen_rebin/gen_frac_radius: {ops.count(0)} gen_rebin + {ops.count(1)} gen_frac_radius (float64) + {ops.count(2)} (float32 X) calls on 4 real SFrame frames "
          f"(tied ring radii, 120000-value 2-block case, NaN data, 13 error-path kinds): bit-identical outputs and error texts")


DRIVER = r"""
use std::io::{Read, Write};
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    fn arr(v: &[f64], i: &mut usize) -> Vec<f64> { let n = v[*i] as usize; let s = v[*i + 1..*i + 1 + n].to_vec(); *i += 1 + n; s }
    while i < v.len() {
        let op = v[i]; i += 1;
        let res: Result<Vec<f64>, String> = if op == 0.0 {
            let a = arr(&v, &mut i); let e = arr(&v, &mut i); let bins = arr(&v, &mut i); let mean = v[i] != 0.0; i += 1;
            lvmdap_rs::fit3d_rebin::gen_rebin(&a, &e, &bins, mean)
        } else if op == 2.0 {
            let x: Vec<f32> = arr(&v, &mut i).iter().map(|&a| a as f32).collect(); let r = arr(&v, &mut i);
            let rmax = v[i]; let none = v[i + 1] != 0.0; let f = v[i + 2]; i += 3;
            lvmdap_rs::fit3d_rebin::gen_frac_radius_x32(&x, &r, if none { None } else { Some(rmax) }, f).map(|y| vec![y])
        } else {
            let x = arr(&v, &mut i); let r = arr(&v, &mut i); let rmax = v[i]; let none = v[i + 1] != 0.0; let f = v[i + 2]; i += 3;
            lvmdap_rs::fit3d_rebin::gen_frac_radius(&x, &r, if none { None } else { Some(rmax) }, f).map(|y| vec![y])
        };
        match res {
            Ok(out) => { o.push(1.0); o.push(out.len() as f64); o.extend(out); }
            Err(e) => { o.push(2.0); o.push(e.len() as f64); o.extend(e.bytes().map(|x| x as f64)); }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
