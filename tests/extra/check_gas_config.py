"""Replay gas_tools.create_ConfigEmissionModel and detect_create_ConfigEmissionModel.

Real LVM spectrum (example frame, both fibers): integer and list chunking, labels, verbose
levels, sort_by_flux, polynomial terms, crossmatch against the shipped LVM long list (with and
without the redshift scan) and against a nameless list (reference unpacking ValueError), the
'unable to identify chunks' branch, plus direct create_ConfigEmissionModel edge cases (-0.0
bounds, NaN flux sorting, single-row broadcast, whole-array sigma/v0 fit flags, default file name
in the working directory). Return values, every written config file and stdout are compared.
"""
import contextlib
import io
import json
import os
import sys
import tempfile
from copy import deepcopy
from pathlib import Path

import numpy as np
from astropy.io import fits

from check_lm_fit import namespace, TOOLS
from check_wls import native_driver, reference


def main():
    ref = sys.argv[1]  # optional argv[2]: binned-frame root (adds binned SFrame cases)
    g = namespace(ref)
    g.update({"io": io, "sys": sys, "copy": deepcopy, "getcwd": os.getcwd, "abspath": os.path.abspath,
              "join": os.path.join, "__c__": 299792.458, "__sigma_to_FWHM__": 2 * (2 * np.log(2)) ** 0.5})
    reference(ref, "lvmdap/pyFIT3D/common/io.py", {"print_verbose"}, g)
    reference(ref, "lvmdap/pyFIT3D/common/stats.py", {"round_up_to_odd", "median_filter", "hyperbolic_fit_par"}, g)
    g["st_median_filter"] = g["median_filter"]
    reference(ref, "lvmdap/pyFIT3D/common/tools.py", {"peak_finder", "list_eml_compare"}, g)
    reference(ref, TOOLS, {"create_ConfigEmissionModel", "detect_create_ConfigEmissionModel"}, g)
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    f = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)
    wl = 3600.0 + 0.5 * np.arange(f.shape[1])
    lit = lambda a: json.dumps([float(x) for x in a])
    code = ["#[allow(non_upper_case_globals)] const NaN: f64 = f64::NAN; use lvmdap_rs::gas_config::*; use std::path::Path;",
            "fn main(){let mut d=String::new(); std::io::stdin().read_line(&mut d).unwrap(); let d=Path::new(d.trim()).to_path_buf();",
            "let mut res:Vec<String>=Vec::new();"]
    out, pres = io.StringIO(), []
    home = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for s in ("py", "rs"):
            (tmp / s).mkdir()
        longl = tmp / "long.txt"; longl.write_text((Path(ref) / "_legacy/emission_lines_long_list_LVM.txt").read_text())
        nameless = tmp / "nameless.txt"; nameless.write_text("6562.85\n6583.45\n4861.36\n5006.84\n")
        k = 0
        def case(pyfun, rsexpr, chdir=False):
            nonlocal k
            k += 1
            os.chdir(tmp / "py")
            try:
                with contextlib.redirect_stdout(out):
                    r = pyfun(str(tmp / "py"))
                pres.append(json.dumps(r, default=float).replace(str(tmp / "py"), "<D>"))
            except (ValueError, TypeError, IndexError) as e:
                pres.append(f"ERR {type(e).__name__}")
            finally:
                os.chdir(home)
            code.append(f"std::env::set_current_dir(d.join(\"rs\")).unwrap(); let o=d.join(\"rs\"); let r={rsexpr};"
                        "res.push(match r {Ok(v)=>serde(v).replace(o.to_str().unwrap(),\"<D>\"), "
                        "Err(e)=>format!(\"ERR {}\", e.split(':').next().unwrap())});")
        det = g["detect_create_ConfigEmissionModel"]
        for fib, (a, b), kw, rkw in [
            (0, (6450, 6800), dict(chunks=5), "chunks:Chunks::N(5)"),
            (1, (4700, 5100), dict(chunks=3, label="L", verbose=1), "chunks:Chunks::N(3),label:Some(\"L\"),verbose:1"),
            (0, (3650, 9800), dict(chunks=[[4800, 5050], [6500, 6800], [9000, 9100], [1, 2]], sort_by_flux=True),
             "chunks:Chunks::List(vec![(4800.0,5050.0),(6500.0,6800.0),(9000.0,9100.0),(1.0,2.0)]),sort_by_flux:true"),
            (1, (6450, 6800), dict(chunks=2, polynomial_order=0, polynomial_coeff_guess=1.5, polynomial_coeff_boundaries=[[-1, 4]]),
             "chunks:Chunks::N(2),polynomial_order:Some(0),polynomial_coeff_guess:Some(&[1.5]),polynomial_coeff_boundaries:Some(&[[-1.0,4.0]])"),
            (0, (6450, 6800), dict(chunks=1, polynomial_order=1, polynomial_coeff_guess=[0.5, -0.0], polynomial_coeff_boundaries=[[0, 1], [-0.0, -0.0]], redshift=0.001, sigma_guess=1.2),
             "chunks:Chunks::N(1),polynomial_order:Some(1),polynomial_coeff_guess:Some(&[0.5,-0.0]),polynomial_coeff_boundaries:Some(&[[0.0,1.0],[-0.0,-0.0]]),redshift:0.001,sigma_guess:1.2"),
            (0, (6450, 6800), dict(chunks=1, crossmatch_list_filename=str(longl), verbose=1),
             f"chunks:Chunks::N(1),crossmatch_list_filename:Some(Path::new({json.dumps(str(longl))})),verbose:1"),
            (1, (4800, 5100), dict(chunks=1, crossmatch_list_filename=str(longl), crossmatch_redshift_search_boundaries=(-0.002, 0.002), verbose=1),
             f"chunks:Chunks::N(1),crossmatch_list_filename:Some(Path::new({json.dumps(str(longl))})),crossmatch_redshift_search_boundaries:Some((-0.002,0.002)),verbose:1"),
            (0, (6450, 6800), dict(chunks=1, crossmatch_list_filename=str(nameless)),
             f"chunks:Chunks::N(1),crossmatch_list_filename:Some(Path::new({json.dumps(str(nameless))}))"),
            (0, (6450, 6800), dict(chunks="x"), "chunks:Chunks::Other"),
            (0, (6450, 6800), dict(chunks=4, peak_find_nsearch=2, peak_find_threshold=1, peak_find_dmin=3, flux_boundaries_fact=[0.1, 10], v0_boundaries_add=[-100, 20]),
             "chunks:Chunks::N(4),peak_find_nsearch:2,peak_find_threshold:1.0,peak_find_dmin:3,flux_boundaries_fact:[0.1,10.0],v0_boundaries_add:[-100.0,20.0]"),
        ] + binned_cases(longl):
            if isinstance(fib, tuple):  # binned SFrame fibre: (wave, flux)
                m = (fib[0] > a) & (fib[0] < b)
                w, fl = fib[0][m], fib[1][m]
            else:
                m = (wl > a) & (wl < b)
                w, fl = wl[m], f[fib, m]
            case(lambda p, w=w, fl=fl, kw=kw: det(w, fl, output_path=p, **kw),
                 f"detect_create_config_emission_model(&{lit(w)},&{lit(fl)},&DetectOpts{{output_path:Some(&o),{rkw},..DetectOpts::default()}})"
                 ".map(|r| r.map(|(a,b,c,d)| (a,b,c,d)))")
        cr = g["create_ConfigEmissionModel"]
        W, F, S, V = [6562.85, 6548.05, 6583.45], [3.0, float("nan"), 3.0], [1.0, 2.0, 1.5], [0.0, -0.0, 10.0]
        for kw, rkw in [(dict(), ""), (dict(sort_by_flux=True, verbose=1), "sort_by_flux:true,verbose:1"),
                        (dict(flux_boundaries=[[-0.0, 5]], sigma_boundaries=[[1, 1], [1, 1], [1, 1]], v0_boundaries=[[0, 0], [0, 0], [-5, 5]]),
                         "flux_boundaries:Some(&[[-0.0,5.0]]),sigma_boundaries:Some(&[[1.0,1.0],[1.0,1.0],[1.0,1.0]]),v0_boundaries:Some(&[[0.0,0.0],[0.0,0.0],[-5.0,5.0]])"),
                        (dict(config_filename="named.conf", polynomial_order=2, polynomial_coeff_guess=[1, 2, 3]),
                         "config_filename:Some(\"named.conf\".into()),polynomial_order:Some(2),polynomial_coeff_guess:Some(&[1.0,2.0,3.0])"),
                        (dict(polynomial_order=1), "polynomial_order:Some(1)")]:
            for use_out in (True, False):
                case(lambda p, kw=kw, u=use_out: cr(W, F, S, V, **({"output_path": p} if u else {}), **kw),
                     f"create_config_emission_model(&{lit(W)},&{lit(F)},&{lit(S)},&{lit(V)},&CreateConfigOpts{{"
                     f"{'output_path:Some(&o),' if use_out else ''}{rkw}{',' if rkw else ''}..Default::default()}})")
        code.append("std::fs::write(d.join(\"res\"),res.join(\"\\n\")).unwrap();}")
        code.insert(1, "fn serde<T: std::fmt::Debug>(v:T)->String{format!(\"{v:?}\")}")
        with native_driver(None, "\n".join(code)) as run:
            sout = run((str(tmp) + "\n").encode()).decode()
        rres = (tmp / "res").read_text().split("\n")
        assert len(rres) == len(pres), (len(rres), len(pres))
        npy = 0
        for i, (a, b) in enumerate(zip(pres, rres)):
            if a.startswith("ERR") or b.startswith("ERR"):
                assert a == b, (i, a, b)
            else:
                npy += 1
                pa = json.loads(a)
                assert normalize(pa) == b, (i, normalize(pa)[:300], b[:300])
        exp = out.getvalue().replace(str(tmp / "py"), "<D>")
        got = sout.replace(str(tmp / "rs"), "<D>")
        if exp != got:
            import difflib
            print("".join(list(difflib.unified_diff(exp.splitlines(True), got.splitlines(True)))[:30])); sys.exit(1)
        pyf = sorted(p.name for p in (tmp / "py").iterdir())
        assert pyf == sorted(p.name for p in (tmp / "rs").iterdir()), pyf
        for name in pyf:
            assert (tmp / "py" / name).read_bytes() == (tmp / "rs" / name).read_bytes(), name
        print(f"create/detect_create_ConfigEmissionModel: {k} calls ({npy} returns, {k - npy} identical errors/None), "
              f"{len(pyf)} config files byte-identical, stdout ({len(got)} chars) identical")


def binned_cases(longl):
    """With a binned-frame root as argv[2]: the two brightest-Halpha fibres of each binned SFrame (flux in 1e-16
    units), in an Halpha and an Hbeta-[OIII] window, with crossmatch against the shipped LVM long list and the
    redshift scan."""
    if len(sys.argv) < 3:
        return []
    from check_linked_lines import frames
    out = []
    for name, wave, flux, err, lsf in frames(sys.argv[2]):
        on = (wave > 6555) & (wave < 6572)
        ha = np.nansum(flux[:, on], axis=1)
        for fib in np.argsort(np.where(np.isfinite(ha), ha, -np.inf))[::-1][:2]:
            fl = np.nan_to_num(flux[fib])
            for (a, b), kw, rkw in (
                    ((6450, 6800), dict(chunks=1, crossmatch_list_filename=str(longl), crossmatch_redshift_search_boundaries=(-0.002, 0.002), verbose=1),
                     f"chunks:Chunks::N(1),crossmatch_list_filename:Some(Path::new({json.dumps(str(longl))})),crossmatch_redshift_search_boundaries:Some((-0.002,0.002)),verbose:1"),
                    ((4800, 5100), dict(chunks=2, crossmatch_list_filename=str(longl), sort_by_flux=True),
                     f"chunks:Chunks::N(2),crossmatch_list_filename:Some(Path::new({json.dumps(str(longl))})),sort_by_flux:true")):
                lab = f"B{len(out)}"  # distinct file names, so every written config is compared
                out.append(((wave, fl), (a, b), dict(kw, label=lab), rkw + f',label:Some("{lab}")'))
    return out


def normalize(v):
    """Rust Debug rendering of the Python return value."""
    if v is None:
        return "None"
    def one(x):
        if isinstance(x, str):
            return json.dumps(x)
        if isinstance(x, list):
            return "[" + ", ".join(one(y) for y in x) + "]"
        r = repr(float(x))
        return r if r not in ("nan", "inf", "-inf") else {"nan": "NaN", "inf": "inf", "-inf": "-inf"}[r]
    if isinstance(v, list) and len(v) == 4 and isinstance(v[0], list):
        return "Some((" + ", ".join(one(x) for x in v) + "))"
    return "(" + ", ".join(one(x) for x in v) + ")"


if __name__ == "__main__":
    main()
