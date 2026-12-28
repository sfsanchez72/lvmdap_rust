"""Replay residual_continuum.{uses_weighted_spline, scale_from_args, nspline_width, metadata} and
dap_core.{_weighted_continuum_mask, _residual_continuum} (wspline / nspline / spline legacy paths) on the
real m_lvmSCFrame-00006109 fibres with real line masks and the real LVM band mask, bit for bit."""
import argparse, sys, tempfile, types
from pathlib import Path
import numpy as np
from astropy.io import fits
from scipy.interpolate import UnivariateSpline, make_smoothing_spline
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_dap_stats import lit, rs_str


def setting(v):
    if v is None: return "Setting::None"
    if isinstance(v, bool): return f"Setting::Bool({'true' if v else 'false'})"
    if isinstance(v, (int, float)): return f"Setting::Num({lit(float(v))})"
    return f"Setting::Text({rs_str(v)}.into())"


def rs_args(d):
    at = ",".join(f"({rs_str(k)}.into(),{setting(v)})" for k, v in d.items() if k != "w_range")
    wr = f"Some(({lit(d['w_range'][0])},{lit(d['w_range'][1])}))" if "w_range" in d else "None"
    return f"Args{{attrs:vec![{at}], w_range:{wr}}}"


def main():
    ref = sys.argv[1]
    rc = {"np": np, "make_smoothing_spline": make_smoothing_spline, "CLIP_SIGMA": 3.0, "CLIP_PASSES": 3, "DEFAULT_SCALE": 25.0}
    reference(ref, "lvmdap/residual_continuum.py", {"uses_weighted_spline", "scale_from_args", "nspline_width", "metadata", "weighted_spline"}, rc)
    mod = types.ModuleType("lvmdap.residual_continuum"); mod.__dict__.update(rc)
    sys.modules["lvmdap.residual_continuum"] = mod
    g0 = {"np": np, "UnivariateSpline": UnivariateSpline, "Legendre": __import__("numpy.polynomial", fromlist=["Legendre"]).Legendre}
    reference(ref, "lvmdap/dap_tools.py", {"median_fit_spectrum"}, g0)
    g = {"np": np, "Path": Path, "median_fit_spectrum": g0["median_fit_spectrum"]}
    reference(ref, "lvmdap/dap_core.py", {"fit_masked_residual_continuum", "load_general_wavelength_mask",
                                          "_weighted_continuum_mask", "_residual_continuum"}, g)
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    F = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)
    E = np.asarray(fits.getdata(data / "e_m_lvmSCFrame-00006109.fits"), float)
    wl = 3600.0 + 0.5 * np.arange(F.shape[1])
    cat = [float(l.split()[0]) for l in (Path(ref) / "_legacy/emission_lines_long_list_LVM.txt").read_text().splitlines() if l.strip()]
    band = str(Path(ref) / "_legacy/mask_bands_LVM.txt")
    linemask = np.zeros(wl.size, bool)
    for c in cat:
        linemask |= np.abs(wl - c) < 6.0
    arg_sets = [{}, {"smooth_method": "wspline"}, {"smooth_method": "wspline", "n_medium": 30.0},
                {"smooth_method": "wspline", "n_medium": " 12.5 "}, {"smooth_method": "wspline", "n_medium": True},
                {"smooth_method": "wspline", "n_medium": 0.0}, {"smooth_method": "wspline", "n_medium": "nan"},
                {"smooth_method": "wspline", "n_medium": "abc"}, {"smooth_method": "wspline", "n_medium": None},
                {"smooth_method": "nspline"}, {"smooth_method": "nspline", "nsp_width": 80.0},
                {"smooth_method": "nspline", "nsp_width": -1.0}, {"smooth_method": "spline"}, {"smooth_method": None},
                {"smooth_method": "wspline", "mask_file": band, "w_range": (3700.0, 9000.0)},
                {"smooth_method": "wspline", "mask_file": "none", "w_range": (3600.0, 9800.0)},
                {"smooth_method": "nspline", "nsp_width": 40.0, "mask_file": band}]
    tmp = Path(tempfile.mkdtemp())
    pf, pt, rs = [], [], []
    bads = [np.abs(F[f]) > 5 * np.nanstd(F[f]) for f in (0, 1)]
    ress = [F[f] - np.nanmedian(F[f]) for f in (0, 1)]
    np.r_[F[0], F[1], E[0], E[1], linemask.astype(float), bads[0], bads[1], ress[0], ress[1]].tofile(tmp / "in.bin")

    def call(fn, *a, **k):
        try:
            return fn(*a, **k), None
        except Exception as e:
            return None, f"{type(e).__name__}: {e}"
    for ai, d in enumerate(arg_sets):
        args = argparse.Namespace(**d)
        for name in ("uses_weighted_spline", "scale_from_args", "nspline_width", "metadata"):
            r, err = call(rc[name], args)
            if err: pt.append(err)
            elif name == "metadata": pt.append(";".join(f"{k}={v!r}" for k, v in r.items()))
            else: pf.append(float(r))
        rs.append(f"let a={rs_args(d)}; o.push(uses_weighted_spline(&a) as i64 as f64);"
                  f" match scale_from_args(&a) {{ Ok(x)=>o.push(x), Err(e)=>t.push(e) }}"
                  f" match nspline_width(&a) {{ Ok(x)=>o.push(x), Err(e)=>t.push(e) }}"
                  f" match metadata(&a) {{ Ok(m)=>t.push(m.iter().map(|(k,v)| match v {{ Meta::F(x)=>format!(\"{{k}}={{}}\", lvmdap_rs::npcompat::py_repr_f64(*x)), Meta::I(i)=>format!(\"{{k}}={{i}}\") }}).collect::<Vec<_>>().join(\";\")), Err(e)=>t.push(e) }}")
        for fib in (0, 1):
            for bp, sel in ((None, None), ("bad", None), ("bad", "sel")):
                bad = bads[fib] if bp else None
                selm = (wl > 3800) & (wl < 9300) if sel else None
                m, err = call(g["_weighted_continuum_mask"], args, wl, F[fib], linemask, bad, selm)
                if err: pt.append(err)
                elif m is None: pt.append("None")
                else: pt.append("mask"); pf.extend(m.astype(float))
                res = ress[fib]
                r, err = call(g["_residual_continuum"], args, wl, res, linemask, E[fib], 11, bad_pixels=m if m is not None else bad,
                              legacy_direct=(sel is not None), method=("legendre" if sel else "spline"), degree=11, spline_k=3, spline_s=0.0, min_points_bin=3)
                if err: pt.append(err)
                else: pf.extend(np.r_[r[0], float(r[1]), float(r[2])])
                bad_rs = f"Some(&bad[..])" if bp else "None"
                sel_rs = "Some(&sel[..])" if sel else "None"
                rs.append(f"{{ let f=&v[{fib}*nw..{fib+1}*nw]; let e=&v[(2+{fib})*nw..(3+{fib})*nw]; let bad:Vec<bool>=v[(5+{fib})*nw..(6+{fib})*nw].iter().map(|&x| x!=0.0).collect(); let sel:Vec<bool>=wl.iter().map(|&w| w>3800.0&&w<9300.0).collect(); let _=(&bad,&sel);"
                          f" let m=weighted_continuum_mask(&a,&wl,f,&lm,{bad_rs},{sel_rs});"
                          f" let mm:Option<Vec<bool>>=match &m {{ Err(e)=>{{t.push(e.clone()); None}}, Ok(None)=>{{t.push(\"None\".into()); None}}, Ok(Some(x))=>{{t.push(\"mask\".into()); o.extend(x.iter().map(|&b| b as i64 as f64)); Some(x.clone())}} }};"
                          f" let res=&v[(7+{fib})*nw..(8+{fib})*nw];"
                          f" let bpx:Option<&[bool]>=match &mm {{ Some(x)=>Some(&x[..]), None=>{bad_rs} }};"
                          f" match residual_continuum(&a,&wl,res,&lm,e,11.0,bpx,{'true' if sel else 'false'},&Legacy{{method:\"{"legendre" if sel else "spline"}\".into(),degree:11,spline_k:3,spline_s:0.0,min_points_bin:3}}) {{"
                          f" Ok((tr,s,n))=>{{ o.extend(tr); o.push(s); o.push(n as f64); }}, Err(e)=>t.push(e) }} }}")
    code = f"""use lvmdap_rs::residual_cont::*;
use lvmdap_rs::dap_models::Setting;
fn rd(p:&str)->Vec<f64>{{std::fs::read(p).unwrap().chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect()}}
fn main(){{ let wl:Vec<f64>=(0..{wl.size}).map(|i| 3600.0+0.5*(i as f64)).collect(); let nw=wl.len(); let v=rd("{tmp}/in.bin");
 let lm:Vec<bool>=v[4*nw..5*nw].iter().map(|&x| x!=0.0).collect(); let mut o:Vec<f64>=Vec::new(); let mut t:Vec<String>=Vec::new();
{chr(10).join(rs)}
 std::fs::write("{tmp}/o.bin", o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap(); std::fs::write("{tmp}/t.txt", t.join("\\n")).unwrap(); }}
"""
    with native_driver(None, code) as run:
        run(b"")
    got = np.fromfile(tmp / "o.bin"); w = np.asarray(pf, float)
    gt = (tmp / "t.txt").read_text().split("\n")
    if gt != pt:
        k = next((i for i in range(min(len(gt), len(pt))) if gt[i] != pt[i]), None)
        raise SystemExit(f"TEXT MISMATCH {len(pt)}/{len(gt)} at {k}: py {pt[k] if k is not None else None!r} rs {gt[k] if k is not None else None!r}")
    if not (w.size == got.size and np.array_equal(w.view(np.int64), got.view(np.int64))):
        k = next((i for i in range(min(w.size, got.size)) if w[i:i+1].view(np.int64)[0] != got[i:i+1].view(np.int64)[0]), None)
        raise SystemExit(f"MISMATCH {w.size}/{got.size} at {k}: py {w[k]!r} rs {got[k]!r}")
    errs = sorted({x.split(":")[0] for x in pt if "Error" in x})
    print(f"residual continuum helpers on real fibres: {len(arg_sets)} argument sets x 6 (fibre, bad pixels, stellar selection): "
          f"{len(pt)} text/error records and {w.size} values identical; error types {errs}")


if __name__ == "__main__":
    main()
