"""Direct replay of dap_tools.running_std_spec and process_elines_spec on the real m_lvmSCFrame-00006109 fibres
(eline spectrum from the reference decompose_spectrum, real LVM catalogue), bit for bit including verbose prints."""
import contextlib, io, sys, tempfile, warnings
from copy import deepcopy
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
    g = {"np": np, "copy": deepcopy, "sys": sys, "warnings": warnings, "__sigma_to_FWHM__": 2 * (2 * np.log(2)) ** 0.5,
         "UnivariateSpline": UnivariateSpline, "Legendre": Legendre, "InsufficientEmissionLineDataError": InsufficientEmissionLineDataError}
    reference(ref, "lvmdap/pyFIT3D/common/io.py", {"print_verbose"}, g)
    reference(ref, "lvmdap/pyFIT3D/common/stats.py", {"round_up_to_odd", "median_filter", "hyperbolic_fit_par"}, g)
    g["st_median_filter"] = g["median_filter"]
    reference(ref, "lvmdap/pyFIT3D/common/tools.py", {"peak_finder"}, g)
    reference(ref, "lvmdap/dap_tools.py", {"median_fit_spectrum", "decompose_spectrum", "interpolate_emission_line_regions", "eline",
                                           "running_std_spec", "process_elines_spec"}, g)
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    F = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)
    E = np.asarray(fits.getdata(data / "e_m_lvmSCFrame-00006109.fits"), float)
    wl = 3600.0 + 0.5 * np.arange(F.shape[1])
    rest = np.array([float(l.split()[0]) for l in (Path(ref) / "_legacy/emission_lines_long_list_LVM.txt").read_text().splitlines() if l.strip()])
    tab = Table({"wl": rest})
    lsf = 0.8 + 0.00004 * np.arange(wl.size)
    bad = np.zeros(wl.size, bool); bad[3000:3050] = True
    el = [g["decompose_spectrum"](wl, F[f], 3, 5, 21, n_iter=5)["eline_only"] for f in (0, 1)]
    tmp = Path(tempfile.mkdtemp())
    np.r_[F[0], F[1], E[0], E[1], el[0], el[1], lsf, bad.astype(float), rest].tofile(tmp / "in.bin")
    want, pt, rs = [], [], []
    for fib in (0, 1):
        for width, mode, ddof in ((5, "pixels", 1), (11, "pixels", 0), (3.0, "wavelength", 1), (12.5, "wavelength", 1), (1, "pixels", 1)):
            try:
                want.append(np.asarray(g["running_std_spec"](wl, el[fib], width, mode=mode, ddof=ddof), float)); pt.append("ok")
            except Exception as e:
                pt.append(f"{type(e).__name__}: {e}")
            rs.append(f"match running_std_spec(&wl,f(4+{fib}),{lit(float(width))},{'true' if mode == 'pixels' else 'false'},{ddof}) {{ Ok(v)=>{{ o.extend(v); t.push(\"ok\".into()); }}, Err(e)=>t.push(e) }}")
        for z, thr, ncut, sm, vt, verb, use_bad, interp in ((0.0, 1.0, 2.0, 5, 150.0, True, False, True), (0.0003, 0.5, 3.0, 7, 60.0, True, True, True),
                                                             (0.0, 2.0, 1.0, 5, 150.0, False, False, False), (0.001, 1.0, 2.0, 9, 15.0, True, True, False)):
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    r = g["process_elines_spec"](wl, F[fib], E[fib], el[fib], lsf, tab, z_guess=z, peak_threshold=thr, n_cut_peaks=ncut, smooth_size=sm,
                                                 velocity_tolerance=vt, do_plot=0, verbose=verb, bad_pixel_mask=bad if use_bad else None, interpolate_stellar=interp)
                pt.extend(x for x in buf.getvalue().split("\n") if x != ""); pt.append("ok")
                for k in ("emission_model", "stellar_spectrum", "stellar_line_mask", "w_peaks", "f_peaks", "mask_good_peaks", "mask_matched_peaks", "noise"):
                    want.append(np.asarray(r[k], float).ravel())
            except Exception as e:
                pt.extend(x for x in buf.getvalue().split("\n") if x != ""); pt.append(f"{type(e).__name__}: {e}")
            rs.append(f"{{ let mut log=Vec::new(); let r=process_elines_spec(&wl,f({fib}),f(2+{fib}),f(4+{fib}),&lsf,&rest,{lit(z)},{lit(thr)},{lit(ncut)},{sm},{lit(vt)},{'true' if verb else 'false'},"
                      f"{'Some(&bad[..])' if use_bad else 'None'},{'true' if interp else 'false'},&mut log); for l in log {{ for x in l.split('\\n') {{ if !x.is_empty() {{ t.push(x.to_string()); }} }} }}"
                      f" match r {{ Ok(d)=>{{ t.push(\"ok\".into()); o.extend(d.emission_model.iter().copied()); o.extend(d.stellar_spectrum.iter().copied()); o.extend(d.stellar_line_mask.iter().map(|&b| b as i64 as f64));"
                      f" o.extend(d.w_peaks.iter().copied()); o.extend(d.f_peaks.iter().copied()); o.extend(d.mask_good_peaks.iter().map(|&b| b as i64 as f64)); o.extend(d.mask_matched_peaks.iter().map(|&b| b as i64 as f64)); o.extend(d.noise.iter().copied()); }},"
                      f" Err(e)=>t.push(e) }} }}")
    nw = wl.size; nr = rest.size
    code = f"""use lvmdap_rs::elines::*;
fn rd(p:&str)->Vec<f64>{{std::fs::read(p).unwrap().chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect()}}
fn main(){{ let nw={nw}; let wl:Vec<f64>=(0..nw).map(|i| 3600.0+0.5*(i as f64)).collect(); let v=rd("{tmp}/in.bin"); let f=|k:usize| &v[k*nw..(k+1)*nw];
 let lsf=v[6*nw..7*nw].to_vec(); let bad:Vec<bool>=v[7*nw..8*nw].iter().map(|&x| x!=0.0).collect(); let rest=v[8*nw..8*nw+{nr}].to_vec();
 let mut o:Vec<f64>=Vec::new(); let mut t:Vec<String>=Vec::new();
{chr(10).join(rs)}
 std::fs::write("{tmp}/o.bin", o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap(); std::fs::write("{tmp}/t.txt", t.join("\\n")).unwrap(); }}
"""
    with native_driver(None, code) as runr:
        runr(b"")
    got = np.fromfile(tmp / "o.bin"); w = np.concatenate(want)
    gt = (tmp / "t.txt").read_text().split("\n")
    if gt != pt:
        k = next((i for i in range(min(len(gt), len(pt))) if gt[i] != pt[i]), min(len(gt), len(pt)))
        raise SystemExit(f"TEXT MISMATCH {len(pt)}/{len(gt)} at {k}: py {pt[k:k+2]} rs {gt[k:k+2]}")
    if not (w.size == got.size and np.array_equal(w.view(np.int64), got.view(np.int64))):
        k = next((i for i in range(min(w.size, got.size)) if w[i:i+1].view(np.int64)[0] != got[i:i+1].view(np.int64)[0]), None)
        raise SystemExit(f"MISMATCH {w.size}/{got.size} at {k}: py {w[k]!r} rs {got[k]!r}")
    print(f"running_std_spec (10 cases, pixel/wavelength modes) and process_elines_spec (8 real-fibre cases, verbose, bad pixels, "
          f"interpolate_stellar on/off): {len(pt)} printed/status lines and {w.size} values identical")


if __name__ == "__main__":
    main()
