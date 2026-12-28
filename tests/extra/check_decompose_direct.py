"""Direct replay of dap_tools.decompose_spectrum, decompose_spectrum_masked_iterative (spline, legendre and an
invalid method) and interpolate_emission_line_regions on the real m_lvmSCFrame-00006109 fibres with the real LVM
line catalogue, bit for bit including warnings and errors."""
import sys, tempfile, warnings
from pathlib import Path
import numpy as np
from numpy.polynomial import Legendre
from astropy.io import fits
from astropy.table import Table
from scipy.interpolate import UnivariateSpline
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wls import native_driver, reference
from check_dap_stats import lit


class InsufficientEmissionLineDataError(ValueError):
    pass


def main():
    ref = sys.argv[1]
    g = {"np": np, "warnings": warnings, "UnivariateSpline": UnivariateSpline, "Legendre": Legendre,
         "InsufficientEmissionLineDataError": InsufficientEmissionLineDataError}
    reference(ref, "lvmdap/dap_tools.py", {"median_fit_spectrum", "decompose_spectrum", "decompose_spectrum_masked_iterative",
                                           "interpolate_emission_line_regions"}, g)
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    F = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)
    wl = 3600.0 + 0.5 * np.arange(F.shape[1])
    rest = np.array([float(l.split()[0]) for l in (Path(ref) / "_legacy/emission_lines_long_list_LVM.txt").read_text().splitlines() if l.strip()])
    tab = Table({"wl": rest})
    lsf = 0.8 + 0.00004 * np.arange(wl.size)
    bad = np.zeros(wl.size, bool); bad[3000:3050] = True; bad[::211] = True
    cont = np.zeros(wl.size, bool); cont[9000:9100] = True
    tmp = Path(tempfile.mkdtemp())
    np.r_[F[0], F[1], lsf, bad.astype(float), cont.astype(float), rest].tofile(tmp / "in.bin")
    want, pt, rs = [], [], []

    def run(fn, keys, *a, **k):
        with warnings.catch_warnings(record=True) as wr:
            warnings.simplefilter("always")
            try:
                r = fn(*a, **k)
                if isinstance(r, tuple): r = dict(zip(keys, r))
                for key in keys: want.append(np.asarray(r[key], float).ravel())
                pt.extend(str(w.message) for w in wr)
                pt.append("ok")
            except Exception as e:
                pt.extend(str(w.message) for w in wr)
                pt.append(f"{type(e).__name__}: {e}")
    dk = ["trend_cw", "trend_cw_broad", "eline_only", "st_flux_cw", "pos_abs_flux_cw", "bg_spec", "res_bg_spec"]
    mk = dk + ["line_mask", "stellar_interpolated", "eline_residual"]
    for fib in (0, 1):
        for (nn, nm, nb, it) in ((3, 5, 11, 11), (3, 5, 21, 5), (2, 7, 40, 3)):
            for meth, deg in (("spline", 11), ("legendre", 11), ("legendre", 4), ("wspline", 11)):
                run(g["decompose_spectrum"], dk, wl, F[fib], nn, nm, nb, n_iter=it, method=meth, degree=deg)
                rs.append(f"push_d(decompose_spectrum_with(&wl,f({fib}),{nn}.0,{nm}.0,{nb}.0,{it},&cfg(\"{meth}\",{deg})),&mut o,&mut t);")
        for z, ns, use_bad, use_cont, meth, deg, nb in ((0.0, 3.0, False, False, "spline", 11, 21), (0.001, 3.0, True, False, "spline", 11, 21),
                                                       (0.0, 2.0, True, True, "legendre", 11, 21), (0.0005, 3.0, False, True, "legendre", 7, 40),
                                                       (0.0, 3.0, False, False, "wspline", 11, 21), (0.0, 0.0, True, False, "spline", 11, 11),
                                                       (-1.0, 3.0, False, False, "spline", 11, 21), (0.0, -1.0, False, False, "spline", 11, 21)):
            run(g["decompose_spectrum_masked_iterative"], mk, wl, F[fib], 3, 5, nb, tab_el=tab, redshift=z, mask_nsigma=ns, lsf=lsf,
                bad_pixel_mask=bad if use_bad else None, continuum_mask=cont if use_cont else None, n_iter=5, method=meth, degree=deg)
            rs.append(f"push_m(decompose_spectrum_masked_iterative_with(&wl,f({fib}),3.0,5.0,{nb}.0,Some(&rest),{lit(z)},{lit(ns)},&lsf,"
                      f"{'Some(&bad[..])' if use_bad else 'None'},{'Some(&cont[..])' if use_cont else 'None'},5,&cfg(\"{meth}\",{deg})),&mut o,&mut t);")
        for z, ns, use_bad, use_cont in ((0.0, 3.0, False, False), (0.001, 3.0, True, True), (0.0, 50.0, False, False), (0.0, 600.0, True, False), (0.2, 3.0, False, False)):
            run(g["interpolate_emission_line_regions"], ["cleaned", "line_mask"], wl, F[fib], lsf, tab, z, mask_nsigma=ns,
                bad_pixel_mask=bad if use_bad else None, continuum_mask=cont if use_cont else None)
            rs.append(f"match interpolate_emission_line_regions(&wl,f({fib}),&lsf,&rest,{lit(z)},{lit(ns)},{'Some(&bad[..])' if use_bad else 'None'},"
                      f"{'Some(&cont[..])' if use_cont else 'None'}) {{ Ok((c,m))=>{{ o.extend(c); o.extend(m.iter().map(|&b| b as i64 as f64)); t.push(\"ok\".into()); }}, Err(e)=>t.push(e) }}")
    nw = wl.size; nr = rest.size
    code = f"""use lvmdap_rs::decompose::*;
fn rd(p:&str)->Vec<f64>{{std::fs::read(p).unwrap().chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect()}}
fn cfg(m:&str,d:i64)->FitCfg{{ FitCfg{{method:m.into(),degree:d,..FitCfg::default()}} }}
fn push_d(r:Result<Decomposition,String>,o:&mut Vec<f64>,t:&mut Vec<String>){{ match r {{ Ok(d)=>{{ for v in [&d.trend_cw,&d.trend_cw_broad,&d.eline_only,&d.st_flux_cw,&d.pos_abs_flux_cw,&d.bg_spec,&d.res_bg_spec] {{ o.extend(v.iter().copied()); }} t.extend(d.warnings.iter().cloned()); t.push("ok".into()); }}, Err(e)=>t.push(e) }} }}
fn push_m(r:Result<MaskedDecomposition,String>,o:&mut Vec<f64>,t:&mut Vec<String>){{ match r {{ Ok(d)=>{{ for v in [&d.trend_cw,&d.trend_cw_broad,&d.eline_only,&d.st_flux_cw,&d.pos_abs_flux_cw,&d.bg_spec,&d.res_bg_spec] {{ o.extend(v.iter().copied()); }}
  o.extend(d.line_mask.iter().map(|&b| b as i64 as f64)); o.extend(d.stellar_interpolated.iter().copied()); o.extend(d.eline_residual.iter().copied()); t.extend(d.warnings.iter().cloned()); t.push("ok".into()); }}, Err(e)=>t.push(e) }} }}
fn main(){{ let nw={nw}; let wl:Vec<f64>=(0..nw).map(|i| 3600.0+0.5*(i as f64)).collect(); let v=rd("{tmp}/in.bin"); let f=|k:usize| &v[k*nw..(k+1)*nw];
 let lsf=v[2*nw..3*nw].to_vec(); let bad:Vec<bool>=v[3*nw..4*nw].iter().map(|&x| x!=0.0).collect(); let cont:Vec<bool>=v[4*nw..5*nw].iter().map(|&x| x!=0.0).collect();
 let rest=v[5*nw..5*nw+{nr}].to_vec(); let mut o:Vec<f64>=Vec::new(); let mut t:Vec<String>=Vec::new();
{chr(10).join(rs)}
 std::fs::write("{tmp}/o.bin", o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap(); std::fs::write("{tmp}/t.txt", t.join("\\n")).unwrap(); }}
"""
    with native_driver(None, code) as runr:
        runr(b"")
    got = np.fromfile(tmp / "o.bin"); w = np.concatenate(want)
    gt = (tmp / "t.txt").read_text().split("\n")
    if gt != pt:
        k = next((i for i in range(min(len(gt), len(pt))) if gt[i] != pt[i]), min(len(gt), len(pt)))
        raise SystemExit(f"TEXT MISMATCH {len(pt)}/{len(gt)} at {k}: py {pt[k:k+1]} rs {gt[k:k+1]}")
    if not (w.size == got.size and np.array_equal(w.view(np.int64), got.view(np.int64))):
        k = next((i for i in range(min(w.size, got.size)) if w[i:i+1].view(np.int64)[0] != got[i:i+1].view(np.int64)[0]), None)
        raise SystemExit(f"MISMATCH {w.size}/{got.size} at {k}: py {w[k]!r} rs {got[k]!r}")
    errs = sorted({x.split(":")[0] for x in pt if "Error" in x})
    print(f"decompose_spectrum (24), decompose_spectrum_masked_iterative (16) and interpolate_emission_line_regions (10) on real fibres, "
          f"spline/legendre/invalid method: {len(pt)} status/warning lines and {w.size} values identical; errors {errs}")


if __name__ == "__main__":
    main()
