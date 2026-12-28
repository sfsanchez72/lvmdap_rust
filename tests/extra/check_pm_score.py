"""Replay dap_core.score_pm_cluster_common_pixels, choose_fit3d_recovery, _pm_fit3d_background and
resolve_pilot_fit on the real m_lvmSCFrame-00006109 fibres (Gaussian PM parameters measured near the observed
lines), bit for bit, with NumPy's BLAS matmul/dot."""
import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_dap_stats import lit, rs_str


def main():
    ref = sys.argv[1]
    g = {"np": np, "argparse": argparse}
    reference(ref, "lvmdap/dap_core.py", {"score_pm_cluster_common_pixels", "choose_fit3d_recovery", "_pm_fit3d_background",
                                          "resolve_pilot_fit", "str_to_bool"}, g)
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    F = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)
    E = np.asarray(fits.getdata(data / "e_m_lvmSCFrame-00006109.fits"), float)
    wl = 3600.0 + 0.5 * np.arange(F.shape[1])
    rng = np.random.default_rng(17)
    bad = (~np.isfinite(F[0])) | (rng.random(wl.size) < 0.03)
    clusters = [[6562.85], [6548.05, 6562.85, 6583.45], [6716.44, 6730.82], [4958.91, 5006.84], [9790.0]]
    tmp = Path(tempfile.mkdtemp())
    np.r_[F[0], F[1], E[0], E[1], bad.astype(float)].tofile(tmp / "in.bin")
    want, rs = [], []

    def params_for(fib, rest, ncol, variant):
        p = np.zeros((len(rest) + (variant % 2), ncol))
        for j, r in enumerate(rest):
            win = np.abs(wl - r) < 3.0
            p[j, 1] = np.nansum(F[fib, win] - np.nanmedian(F[fib])) * 0.5 * (1.0 + 0.1 * variant)
            p[j, 2] = 1.3 + 0.1 * j + 0.05 * variant
            p[j, 3] = -22.0 + 5.0 * variant
        if variant % 2:
            p[-1, :] = [1.2, -3e-4, 2e-8, np.nan, np.inf][:ncol] + [0.0] * max(0, ncol - 5)
        if variant == 4:
            p[0, 2] = 0.0
        if variant == 5:
            p[0, 3] = np.nan
        return p

    for fib in (0, 1):
        for rest in clusters:
            for ncol in (4, 9):
                for variant in range(6):
                    for z, ub, pad in ((-22.0 / 299792.458, False, 30.0), (1e-4, True, 12.0)):
                        p = params_for(fib, rest, ncol, variant)
                        s = g["score_pm_cluster_common_pixels"](wl, F[fib], E[fib], rest, p, z, bad_pixel_mask=bad if ub else None, fit_padding=pad)
                        want.append(s)
                        rs.append(f"o.push(score_pm_cluster_common_pixels(&wl,&f[{fib}],&e[{fib}],&[{','.join(lit(r) for r in rest)}],"
                                  f"&[{','.join(lit(x) for x in p.ravel())}],{ncol},{lit(z)},{'Some(&bad[..])' if ub else 'None'},{lit(pad)}).unwrap());")
                    # recovery choice: primary variant vs recovery variant+1
                    pa, pb = params_for(fib, rest, ncol, variant), params_for(fib, rest, ncol, (variant + 1) % 6)
                    for prim, rec in ((pa, pb), (None, pb), (pa, None), (None, None)):
                        r = g["choose_fit3d_recovery"](wl, F[fib], E[fib], rest, 1e-5, None if prim is None else (prim, None),
                                                       None if rec is None else (rec, None), bad_pixel_mask=bad)
                        want.extend([float(r[3]), r[1], r[2]])
                        lit_p = lambda q: "None" if q is None else f"Some((&[{','.join(lit(x) for x in q.ravel())}][..],{ncol}))"
                        rs.append(f"{{ let (u,a,b)=choose_fit3d_recovery(&wl,&f[{fib}],&e[{fib}],&[{','.join(lit(r_) for r_ in rest)}],1e-5,"
                                  f"{lit_p(prim)},{lit_p(rec)},Some(&bad[..])).unwrap(); o.push(if u {{1.0}} else {{0.0}}); o.push(a); o.push(b); }}")
    # background polynomial on the real grid
    for nl, ncol in ((1, 3), (2, 5), (3, 1), (2, 2)):
        p = rng.standard_normal((3, ncol)) * np.array([1.0, 1e-3, 1e-7, 1e-11, 1e-15])[:ncol]
        p[-1, 0] = (np.nan, np.inf, 0.5, -np.inf)[nl % 4]
        r = g["_pm_fit3d_background"](wl, p, nl)
        want.extend([0.0] if r is None else [1.0, *r])
        rs.append(f"match pm_fit3d_background(&wl,&[{','.join(lit(x) for x in p.ravel())}],{ncol},{nl}) {{ None=>o.push(0.0), Some(v)=>{{o.push(1.0); o.extend(v);}} }}")
    pil = []
    for v in (None, "None", " null ", "~", True, False, "yes", "Off", "maybe", 1):
        try:
            pil.append(str(g["resolve_pilot_fit"](v)))
        except ValueError as exc:
            pil.append(f"ERR {exc}")
        arg = "None" if v is None else (f"Some(BoolArg::Bool({'true' if v else 'false'}))" if isinstance(v, bool) else f"Some(BoolArg::Text({rs_str(str(v)).replace('.to_string()','')}))")
        rs.append(f'match resolve_pilot_fit({arg}) {{ Ok(b)=>println!("{{}}", if b {{"True"}} else {{"False"}}), Err(m)=>println!("ERR {{}}", m) }}')
    code = f"""use lvmdap_rs::dap_pm::*; use lvmdap_rs::dap_models::*;
fn rd(p:&str)->Vec<f64>{{std::fs::read(p).unwrap().chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect()}}
fn main(){{ let wl:Vec<f64>=(0..{wl.size}).map(|i| 3600.0+0.5*(i as f64)).collect(); let nw=wl.len(); let v=rd("{tmp}/in.bin");
 let f=[v[..nw].to_vec(),v[nw..2*nw].to_vec()]; let e=[v[2*nw..3*nw].to_vec(),v[3*nw..4*nw].to_vec()];
 let bad:Vec<bool>=v[4*nw..].iter().map(|&x| x!=0.0).collect(); let mut o:Vec<f64>=Vec::new();
{chr(10).join(rs)}
 std::fs::write("{tmp}/o.bin", o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap(); }}
"""
    with native_driver(None, code) as run:
        sout = run(b"").decode().splitlines()
    got = np.fromfile(tmp / "o.bin")
    w = np.asarray(want, float)
    assert sout == pil, (sout, pil)
    if not (w.size == got.size and np.array_equal(w.view(np.int64), got.view(np.int64))):
        k = next((i for i in range(min(w.size, got.size)) if w[i:i+1].view(np.int64)[0] != got[i:i+1].view(np.int64)[0]), None)
        raise SystemExit(f"MISMATCH {w.size}/{got.size} at {k}: py {w[k] if k is not None else ''!r} rs {got[k] if k is not None else ''!r}")
    print(f"score_pm_cluster_common_pixels / choose_fit3d_recovery / _pm_fit3d_background on real fibres: {w.size} values "
          f"({int(np.isfinite(w).sum())} finite) identical; resolve_pilot_fit {len(pil)} results identical")


if __name__ == "__main__":
    main()
