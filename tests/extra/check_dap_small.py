"""Replay of Claude's ports of dap_tools.fit_legendre_polynomial (real SFrame fibre spectra, degrees 0-15, sub-ranges,
NaN y, constant x, empty x) and list_columns (real RSP column names from the shipped dap-4-00006109.rsp.txt plus
unicode names; cols/columnwise/gap variants incl. 0 and negatives). Values bit-exact, printed text and errors exact."""
import contextlib, io, math, re, sys
from collections import Counter
from pathlib import Path
import numpy as np
from astropy.io import fits
from numpy.polynomial import Legendre
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_pek_helpers import text


def main():
    ref, root = sys.argv[1], sys.argv[2]
    from check_wls import native_driver, reference
    from check_batch8_audit import frames
    g = {"np": np, "re": re, "Counter": Counter, "Legendre": Legendre, "math": math}
    reference(ref, "lvmdap/dap_tools.py", {"fit_legendre_polynomial", "list_columns", "header_columns_space"}, g)
    rng = np.random.default_rng(6277)
    want, stream = [], []
    def res(fn):
        try:
            with np.errstate(all="ignore"):
                v = np.asarray(fn(), float)
            want.extend([1, v.size] + list(v))
        except Exception as e:
            want.extend([2] + text(f"{type(e).__name__}: {e}"))
    nfit = 0
    for path in frames(root):
        with fits.open(path) as h:
            wave = np.asarray(h["WAVE"].data, float); flux = np.asarray(h["FLUX"].data, float)
        for fib in rng.integers(0, flux.shape[0], 4):
            for deg in (0, 1, 3, 7, 11, 15):
                lo = int(rng.integers(0, wave.size - 600)); hi = lo + int(rng.integers(50, 600))
                x, y = wave[lo:hi], np.nan_to_num(flux[fib, lo:hi])
                res(lambda: g["fit_legendre_polynomial"](x, y, deg)); stream += [0, x.size, *x, *y, deg]; nfit += 1
        x, y = wave[:300], flux[0, :300].copy(); y[5] = np.nan
        res(lambda: g["fit_legendre_polynomial"](x, y, 3)); stream += [0, x.size, *x, *y, 3]
        xc = np.full(40, 5000.0); yc = np.nan_to_num(flux[1, :40])
        res(lambda: g["fit_legendre_polynomial"](xc, yc, 2)); stream += [0, 40, *xc, *yc, 2]
    res(lambda: g["fit_legendre_polynomial"](np.array([]), np.array([]), 2)); stream += [0, 0, 2]
    names = g["header_columns_space"](str(Path(ref) / "_examples/output_dap/dap-4-00006109.rsp.txt"), 2)
    sets = [names, names[:7], names[:1], ["αβγ", "Hα_flux", "x", "longer_name_é"], []]
    nlc = 0
    for s in sets:
        for cols, colw, gap in ((4, True, 2), (4, False, 2), (3, True, 0), (7, False, 1), (100, True, 2), (1, True, 2), (0, True, 2), (0, False, 2),
                                (-2, True, 2), (-2, False, 2), (5, True, -30)):
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    g["list_columns"](s, cols=cols, columnwise=colw, gap=gap)
                want.extend([1] + text(buf.getvalue()))
            except Exception as e:
                want.extend([2] + text(f"{type(e).__name__}: {e}"))
            stream += [1, len(s)]
            for t in s: stream += text(t)
            stream += [cols, float(colw), gap]
            nlc += 1
    with native_driver(None, DRIVER) as run:
        raw = run(np.asarray(stream, float).tobytes())
    # OpenBLAS xerbla prints LAPACK's DLASCL warning (NaN y) to C stdout, flushed after the binary records;
    # Python prints the same lines to its terminal. Strip exactly that trailing text.
    msg = b" ** On entry to DLASCL parameter number  4 had an illegal value\n"
    nmsg = 0
    while raw.endswith(msg): raw = raw[:-len(msg)]; nmsg += 1
    got = np.frombuffer(raw[:len(raw) // 8 * 8], float)
    if len(raw) % 8: print("unexpected trailing bytes", raw[len(raw) // 8 * 8:]); sys.exit(1)
    want = np.asarray(want, float)
    n = min(got.size, want.size)
    bad = np.flatnonzero(~((got[:n].view(np.uint64) == want[:n].view(np.uint64)) | (np.isnan(got[:n]) & np.isnan(want[:n]))))
    if got.size != want.size or bad.size:
        def recs(a):
            out, i = [], 0
            while i < a.size:
                tag = a[i]; n2 = int(a[i + 1]); out.append((tag, a[i + 2:i + 2 + n2])); i += 2 + n2
            return out
        rg, rw = recs(got), recs(want)
        for k in range(len(rw)):
            if rg[k][0] != rw[k][0] or rg[k][1].size != rw[k][1].size: print("first diff rec", k, rg[k][0], rw[k][0], rg[k][1].size, rw[k][1].size, bytes(np.clip(rg[k][1],0,255).astype(np.uint8))[:300], bytes(np.clip(rw[k][1],0,255).astype(np.uint8))[:300]); break
        print("nrec", len(recs(got)), len(recs(want)), "last", recs(got)[-1][0], bytes(recs(got)[-1][1].astype(np.uint8))[:200], bytes(recs(want)[-1][1].astype(np.uint8))[:200])
        for k, (x, y) in enumerate(zip(recs(got), recs(want))):
            if x[0] != y[0] or x[1].size != y[1].size or not np.array_equal(x[1], y[1], equal_nan=True):
                show = lambda r: bytes(r[1].astype(np.uint8)).decode(errors="replace") if r[0] == 2 or r[1].size and r[1].max() < 256 and k >= nfit + 9 else r[1][:6]
                print("record", k, x[0], y[0], x[1].size, y[1].size); print(repr(show(x))); print(repr(show(y))); break
        print("mismatch", got.size, want.size, bad[:5]); sys.exit(1)
    print(f"(stripped {nmsg} xerbla DLASCL lines from the driver stdout)")
    print(f"dap_tools small: {nfit + 9} fit_legendre_polynomial calls on real SFrame spectra and {nlc} list_columns calls identical ({want.size} values)")


DRIVER = r"""
use std::io::{Read, Write};
fn txt(o: &mut Vec<f64>, s: &str) { o.push(s.len() as f64); o.extend(s.bytes().map(|c| c as f64)); }
fn main() {
    let mut b = Vec::new(); std::io::stdin().read_to_end(&mut b).unwrap();
    let v: Vec<f64> = b.chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect();
    let mut i = 0; let mut o: Vec<f64> = Vec::new();
    while i < v.len() {
        let op = v[i]; i += 1;
        if op == 0.0 {
            let n = v[i] as usize; i += 1; let x = v[i..i + n].to_vec(); i += n; let y = v[i..i + n].to_vec(); i += n; let d = v[i] as i64; i += 1;
            match lvmdap_rs::dap_tools_rsp::fit_legendre_polynomial(&x, &y, d) {
                Ok(r) => { o.push(1.0); o.push(r.len() as f64); o.extend(r); }, Err(e) => { o.push(2.0); txt(&mut o, &e); }
            }
        } else {
            let n = v[i] as usize; i += 1; let mut s = vec![];
            for _ in 0..n { let l = v[i] as usize; let bytes: Vec<u8> = v[i + 1..i + 1 + l].iter().map(|&c| c as u8).collect(); i += 1 + l; s.push(String::from_utf8(bytes).unwrap()); }
            let (cols, colw, gap) = (v[i] as i64, v[i + 1] != 0.0, v[i + 2] as i64); i += 3;
            match lvmdap_rs::dap_tools_rsp::list_columns(&s, cols, colw, gap) {
                Ok(t) => { o.push(1.0); txt(&mut o, &t); }, Err(e) => { o.push(2.0); txt(&mut o, &e); }
            }
        }
    }
    std::io::stdout().lock().write_all(&o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();
}
"""

if __name__ == "__main__":
    main()
