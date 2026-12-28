"""Replay numpy Legendre.fit(...).convert() and dap_tools.median_fit_spectrum (method='legendre', and the
refactored spline path) on the real m_lvmSCFrame-00006109 fibres and real-line-masked residuals, bit for bit."""
import sys, tempfile
from pathlib import Path
import numpy as np
from numpy.polynomial import Legendre
from astropy.io import fits
from scipy.interpolate import UnivariateSpline
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_dap_stats import lit


def main():
    ref = sys.argv[1]
    g = {"np": np, "UnivariateSpline": UnivariateSpline, "Legendre": Legendre}
    reference(ref, "lvmdap/dap_tools.py", {"median_fit_spectrum"}, g)
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    F = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)
    wl = 3600.0 + 0.5 * np.arange(F.shape[1])
    cat = [float(l.split()[0]) for l in (Path(ref) / "_legacy/emission_lines_long_list_LVM.txt").read_text().splitlines() if l.strip()]
    mask = np.zeros(wl.size, bool)
    for c in cat:
        mask |= np.abs(wl - c) < 6.0
    tmp = Path(tempfile.mkdtemp())
    grid = np.linspace(-1.3, 1.2, 37)
    want, rs, blobs = [], [], [grid]
    # direct fits + convert on real node sets
    for fib in (0, 1):
        for a, b, step, deg in ((0, 12401, 400, 11), (2000, 6000, 150, 7), (100, 700, 60, 3), (5000, 5100, 50, 1), (0, 12401, 900, 0), (300, 12000, 25, 11)):
            x = wl[a:b:step].copy(); y = F[fib, a:b:step].copy(); ok = np.isfinite(y); x, y = x[ok], y[ok]
            xn = 2.0 * (x - x.min()) / (x.max() - x.min()) - 1.0
            p = Legendre.fit(xn, y, deg); q = p.convert()
            want.append(np.r_[p.coef, p.domain, q.coef, q(grid)])
            blobs.append(np.r_[xn, y]); rs.append(f"direct({len(blobs)-1},{x.size},{deg},&mut o);")
    for fib in (0, 1):
        for med in (False, True):
            spec = F[fib] - (np.nanmedian(F[fib]) if med else 0.0)
            for msk in (False, True):
                s_in = np.where(mask, np.nan, spec) if msk else spec
                for dw, deg, mp, meth in ((11.0, 11, 3, "legendre"), (75.0, 11, 1, "Legendre"), (300.0, 5, 3, "legendre"),
                                          (2000.0, 11, 1, "legendre"), (11.0, 11, 3, "spline"), (6000.0, 11, 1, "legendre")):
                    t = g["median_fit_spectrum"](wl, s_in, dw, method=meth, degree=deg, spline_k=3, spline_s=0.0, min_points_bin=mp)
                    want.append(np.asarray(t, float))
                    blobs.append(s_in); rs.append(f"mfs({len(blobs)-1},{lit(dw)},\"{meth}\",{deg},{mp},&mut o);")
    offs = np.cumsum([0] + [b.size for b in blobs])
    np.concatenate(blobs).tofile(tmp / "in.bin")
    code = f"""use lvmdap_rs::legendre::*;
fn rd(p:&str)->Vec<f64>{{std::fs::read(p).unwrap().chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect()}}
fn main(){{ let wl:Vec<f64>=(0..{wl.size}).map(|i| 3600.0+0.5*(i as f64)).collect(); let v=rd("{tmp}/in.bin"); let mut o:Vec<f64>=Vec::new();
 let offs:Vec<usize>=vec![{','.join(str(int(q)) for q in offs)}];
 let grid:Vec<f64>=v[offs[0]..offs[1]].to_vec();
 let direct=|b:usize,n:usize,deg:i64,o:&mut Vec<f64>| {{ let s=&v[offs[b]..offs[b+1]]; let (c,d)=legendre_fit(&s[..n],&s[n..2*n],deg).unwrap();
   o.extend(c.iter().copied()); o.push(d.0); o.push(d.1); let q=legendre_convert(&c,d); o.extend(q.iter().copied()); o.extend(legendre_call_unit(&q,&grid)); }};
 let mfs=|b:usize,dw:f64,m:&str,deg:i64,mp:usize,o:&mut Vec<f64>| {{ let s=&v[offs[b]..offs[b+1]]; o.extend(median_fit_spectrum(&wl,s,dw,m,deg,3,0.0,mp).unwrap()); }};
{chr(10).join(rs)}
 std::fs::write("{tmp}/o.bin", o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap(); }}
"""
    with native_driver(None, code) as run:
        run(b"")
    got = np.fromfile(tmp / "o.bin"); w = np.concatenate(want)
    if not (w.size == got.size and np.array_equal(w.view(np.int64), got.view(np.int64))):
        k = next((i for i in range(min(w.size, got.size)) if w[i:i+1].view(np.int64)[0] != got[i:i+1].view(np.int64)[0]), None)
        n = min(w.size, got.size); d = np.nanmax(np.abs(w[:n] - got[:n]) / np.maximum(np.abs(w[:n]), 1e-300))
        raise SystemExit(f"MISMATCH {w.size}/{got.size} at {k}: py {w[k]!r} rs {got[k]!r} max rel {d}")
    print(f"Legendre.fit+convert (12 real node sets, deg 0..11, coefficients/domain/evaluation incl. extrapolation) and "
          f"median_fit_spectrum (48 real-fibre cases: legendre/spline, masks, dw 11..6000): {w.size} values identical")


if __name__ == "__main__":
    main()
