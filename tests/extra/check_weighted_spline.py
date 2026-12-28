"""Replay scipy.interpolate.make_smoothing_spline (given lam; coefficients and evaluation) and
lvmdap.residual_continuum.weighted_spline on the real m_lvmSCFrame-00006109 fibres, bit for bit."""
import sys, tempfile
from pathlib import Path
import numpy as np
from astropy.io import fits
from scipy.interpolate import make_smoothing_spline
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_dap_stats import lit


def main():
    ref = sys.argv[1]
    g = {"np": np, "make_smoothing_spline": make_smoothing_spline, "CLIP_SIGMA": 3.0, "CLIP_PASSES": 3, "DEFAULT_SCALE": 25.0}
    reference(ref, "lvmdap/residual_continuum.py", {"weighted_spline"}, g)
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    F = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)
    E = np.asarray(fits.getdata(data / "e_m_lvmSCFrame-00006109.fits"), float)
    wl = 3600.0 + 0.5 * np.arange(F.shape[1])
    cat = [float(l.split()[0]) for l in (Path(ref) / "_legacy/emission_lines_long_list_LVM.txt").read_text().splitlines() if l.strip()]
    tmp = Path(tempfile.mkdtemp())
    want, rs, blobs = [], [], []
    # direct make_smoothing_spline on real segments
    for fib in (0, 1):
        for a, b, lam in ((1000, 1400, 1e3), (5000, 5900, 3.7e5), (200, 12000, 25.0 ** 4 * 2.0), (3000, 3006, 0.5)):
            x = wl[a:b]; y = F[fib, a:b]; ok = np.isfinite(y); x, y = x[ok], y[ok]
            wts = (E[fib, a:b][ok].min() / E[fib, a:b][ok]) ** 2
            s = make_smoothing_spline(x, y, w=wts, lam=lam)
            want.append(np.r_[s.c, s(x), s(np.r_[x[0] - 3.0, x[-1] + 2.5])])
            blobs.append(np.r_[x, y, wts]); rs.append(f"direct({len(blobs)-1},{x.size},{lit(lam)},&mut o);")
    for fib in (0, 1):
        res = F[fib] - np.nanmedian(F[fib])
        for half, scale in ((0.0, 25.0), (6.0, 25.0), (6.0, 8.0), (10.0, 60.0)):
            mask = np.zeros(wl.size, bool)
            for c in cat:
                mask |= np.abs(wl - c) < half
            tr, sc, rej = g["weighted_spline"](wl, res, mask, E[fib], scale)
            want.append(np.r_[tr, sc, rej])
            blobs.append(np.r_[res, mask.astype(float), E[fib]]); rs.append(f"ws({len(blobs)-1},{lit(scale)},&mut o);")
    offs = np.cumsum([0] + [b.size for b in blobs])
    np.concatenate(blobs).tofile(tmp / "in.bin")
    code = f"""use lvmdap_rs::smoothing_spline::*;
fn rd(p:&str)->Vec<f64>{{std::fs::read(p).unwrap().chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect()}}
fn main(){{ let wl:Vec<f64>=(0..{wl.size}).map(|i| 3600.0+0.5*(i as f64)).collect(); let nw=wl.len(); let v=rd("{tmp}/in.bin"); let mut o:Vec<f64>=Vec::new();
 let offs:Vec<usize>=vec![{','.join(str(int(q)) for q in offs)}];
 let direct=|b:usize,n:usize,lam:f64,o:&mut Vec<f64>| {{ let s=&v[offs[b]..offs[b+1]]; let (x,y,w)=(&s[..n],&s[n..2*n],&s[2*n..3*n]);
   let sp=make_smoothing_spline(x,y,Some(w),lam).unwrap(); o.extend(sp.c.iter().copied()); o.extend(sp.eval(x)); o.extend(sp.eval(&[x[0]-3.0, x[n-1]+2.5])); }};
 let ws=|b:usize,scale:f64,o:&mut Vec<f64>| {{ let s=&v[offs[b]..offs[b+1]]; let m:Vec<bool>=s[nw..2*nw].iter().map(|&q| q!=0.0).collect();
   let (t,sc,rj)=weighted_spline(&wl,&s[..nw],&m,&s[2*nw..3*nw],scale).unwrap(); o.extend(t); o.push(sc); o.push(rj as f64); }};
{chr(10).join(rs)}
 std::fs::write("{tmp}/o.bin", o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap(); }}
"""
    with native_driver(None, code) as run:
        run(b"")
    got = np.fromfile(tmp / "o.bin"); w = np.concatenate(want)
    if not (w.size == got.size and np.array_equal(w.view(np.int64), got.view(np.int64))):
        k = next((i for i in range(min(w.size, got.size)) if w[i:i+1].view(np.int64)[0] != got[i:i+1].view(np.int64)[0]), None)
        d = np.nanmax(np.abs(w[:min(w.size, got.size)] - got[:min(w.size, got.size)]))
        raise SystemExit(f"MISMATCH {w.size}/{got.size} at {k}: py {w[k]!r} rs {got[k]!r} max|diff| {d}")
    print(f"make_smoothing_spline (8 real segments: coefficients, evaluation, extrapolation) and weighted_spline "
          f"(8 real-fibre cases, 3 mask widths, 3 scales, clipping): {w.size} values identical")


if __name__ == "__main__":
    main()
