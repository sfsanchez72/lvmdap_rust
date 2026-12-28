"""Replay dap_core.fit_masked_residual_continuum (spline, as in production) on residuals of the real
m_lvmSCFrame-00006109 fibres with real emission-line masks, bit for bit."""
import sys, tempfile
from pathlib import Path
import numpy as np
from astropy.io import fits
from scipy.interpolate import UnivariateSpline
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_dap_stats import lit


def main():
    ref = sys.argv[1]
    g0 = {"np": np, "UnivariateSpline": UnivariateSpline, "Legendre": __import__("numpy.polynomial", fromlist=["Legendre"]).Legendre}
    reference(ref, "lvmdap/dap_tools.py", {"median_fit_spectrum"}, g0)
    g = {"np": np, "median_fit_spectrum": g0["median_fit_spectrum"]}
    reference(ref, "lvmdap/dap_core.py", {"fit_masked_residual_continuum"}, g)
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    F = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)
    wl = 3600.0 + 0.5 * np.arange(F.shape[1])
    cat = [float(l.split()[0]) for l in (Path(ref) / "_legacy/emission_lines_long_list_LVM.txt").read_text().splitlines() if l.strip()]
    tmp = Path(tempfile.mkdtemp())
    want, rs, blobs = [], [], []
    for fib in (0, 1):
        res = F[fib] - np.nanmedian(F[fib])
        for half in (0.0, 4.0, 8.0):
            mask = np.zeros(wl.size, bool)
            for c in cat:
                mask |= np.abs(wl - c) < half
            for dw, k, mp, meth in ((30.0, 3, 3, "spline"), (75.0, 3, 1, "spline"), (200.0, 2, 3, "spline"), (11.0, 3, 3, "legendre"), (150.0, 3, 1, "legendre")):
                t = g["fit_masked_residual_continuum"](wl, res, mask, dw, method=meth, degree=11, spline_k=k, spline_s=0.0, min_points_bin=mp)
                want.append(t)
                blobs.append(np.r_[res, mask.astype(float)])
                rs.append(f"run({len(blobs)-1},{lit(dw)},\"{meth}\",{k},{mp},&mut o);")
    np.concatenate(blobs).tofile(tmp / "in.bin")
    code = f"""use lvmdap_rs::dap_models::*;
fn rd(p:&str)->Vec<f64>{{std::fs::read(p).unwrap().chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect()}}
fn main(){{ let wl:Vec<f64>=(0..{wl.size}).map(|i| 3600.0+0.5*(i as f64)).collect(); let nw=wl.len(); let v=rd("{tmp}/in.bin"); let mut o:Vec<f64>=Vec::new();
 let run=|b:usize,dw:f64,meth:&str,k:usize,mp:usize,o:&mut Vec<f64>| {{ let s=&v[b*2*nw..(b*2+2)*nw]; let m:Vec<bool>=s[nw..].iter().map(|&x| x!=0.0).collect();
   o.extend(fit_masked_residual_continuum(&wl,&s[..nw],&m,dw,meth,11,k,0.0,mp).unwrap()); }};
{chr(10).join(rs)}
 std::fs::write("{tmp}/o.bin", o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap(); }}
"""
    with native_driver(None, code) as run:
        run(b"")
    got = np.fromfile(tmp / "o.bin"); w = np.concatenate(want)
    if not (w.size == got.size and np.array_equal(w.view(np.int64), got.view(np.int64))):
        k = next((i for i in range(min(w.size, got.size)) if w[i:i+1].view(np.int64)[0] != got[i:i+1].view(np.int64)[0]), None)
        raise SystemExit(f"MISMATCH {w.size}/{got.size} at {k}: py {w[k]!r} rs {got[k]!r}")
    print(f"fit_masked_residual_continuum on real fibres: {len(want)} cases (3 line-mask widths x 5 settings incl. legendre x 2 fibres), {w.size} values identical")


if __name__ == "__main__":
    main()
