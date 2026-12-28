"""Replay of pyFIT3D auto_ssp_spec / auto_ssp_elines_single / auto_ssp_elines_rnd and their lvmdap.modelling.auto_rsp_tools copies
(NameError: auto_ssp_elines_single_main is undefined there) (src/synthesis.rs::auto_ssp_spec) on real LVM fibre
spectra written as text files, with the real pyFIT3D SSP libraries and time.time() pinned in pyFIT3D io.

Python and Rust each run in their own working directory with the same relative output name. Compared: stdout,
the exception class, the next np.random draw, and every file written (names and bytes: elines_, output.*.fits,
coeffs_, chi_sq_). The MC branch always ends with the reference TypeError from
output_coeffs_MC(write_header=True). The spectra are cut to the library coverage and the config is the
production LVM config without [SIII].
"""
import contextlib, io, json, os, sys, tempfile, types, warnings
from pathlib import Path
import numpy as np
from astropy.io import fits
from check_wls import native_driver
from check_stpopsynt_fit import LIB, ERRS

NOW = 1766400000.75
RUST_HEAD = r"""
use lvmdap_rs::{synthesis::*, pyio::Table, gas_output::PyNum, rng::LegacyRandomState}; use std::path::PathBuf;
fn ecode(m:&str)->f64{ for (i,k) in ["ValueError","TypeError","IndexError","AttributeError","UnboundLocalError","LinAlgError","KeyError","NameError"].iter().enumerate() { if m.contains(k) {return i as f64;} } if m.contains("D8") {eprintln!("{m}"); return -9.0;} if m.contains("out_coeffs replaced") {return -8.0;} if m.starts_with("Value(") {return 0.0;} eprintln!("{m}"); 99.0 }
fn pn(v:Option<f64>, int:bool)->Option<PyNum>{ v.map(|x| if int {PyNum::Int(x as i64)} else {PyNum::Float(x)}) }
"""


def import_auto_rsp_tools(ref):
    """lvmdap.modelling.auto_rsp_tools with lvmdap.dap_tools replaced by its pinned binArray, bin1D and
    median_fit_spectrum, because the full dap_tools needs matplotlib, which is not in the replay environment."""
    from check_wls import reference
    from scipy.interpolate import UnivariateSpline
    m = types.ModuleType("lvmdap.dap_tools")
    m.__dict__.update({"np": np, "UnivariateSpline": UnivariateSpline})
    reference(ref, "lvmdap/dap_tools.py", {"binArray", "bin1D", "median_fit_spectrum"}, m.__dict__)
    sys.modules["lvmdap.dap_tools"] = m
    import lvmdap.modelling.auto_rsp_tools as _art
    return _art


def files(d):
    return {p.name: p.read_bytes() for p in sorted(Path(d).iterdir()) if p.is_file()}


def main():
    ref = sys.argv[1]
    sys.path.insert(0, ref)
    import lvmdap.pyFIT3D.common.io as pio
    pio.time = types.SimpleNamespace(time=lambda: NOW)
    from lvmdap.pyFIT3D.common.auto_ssp_tools import auto_ssp_spec, auto_ssp_elines_single, auto_ssp_elines_rnd
    art = import_auto_rsp_tools(ref)
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    F = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)
    E = np.asarray(fits.getdata(data / "e_m_lvmSCFrame-00006109.fits"), float)
    wl0 = 3600.0 + 0.5 * np.arange(F.shape[1])
    lvm_cfg = (Path(ref) / "_legacy/auto_ssp_LVM.config").read_text().splitlines()
    el_file = str(Path(ref) / "_legacy/emission_lines_strong.LVM")
    sky_mask = np.loadtxt(Path(ref) / "_legacy/mask_bands_LVM_sky.txt", ndmin=2)
    P = dict(fib=0, cols=3, var=False, single=False, seed=1234, verbose=0, fit_gas=True, lib=("156", "3"), scale=1.0, wrapper=False,
             sigma_inst=1.0, rs=(0.0, 0.00005, -0.0003, 0.0003), ss=(1, 5, 0.1, 30), avs=(0, 0.1, 0.0, 2.5))
    cases = [dict(P), dict(P, single=True, seed=None), dict(P, cols=4, single=True, verbose=1, fib=1, seed=77),
             dict(P, cols=4, var=True, single=True, seed=5), dict(P, scale=-1.0, single=True, seed=6), dict(P, fit_gas=False, single=True, seed=7),
             dict(P, lib=("miles", None), single=True, seed=8), dict(P, wrapper="single", seed=9), dict(P, scale=-1.0, seed=10), dict(P, wrapper="rnd", fib=1, seed=11),
             dict(P, mod="lvmdap", seed=12), dict(P, mod="lvmdap", wrapper="single", seed=None), dict(P, mod="lvmdap", wrapper="rnd", cols=4, verbose=1, seed=13)]
    sys.argv[0] = "/usr/local/bin/auto_ssp_elines_rnd.py"
    want, outs, pyfiles = [], [], []
    code = [RUST_HEAD, "fn main(){let mut o:Vec<f64>=Vec::new(); let root=std::env::var(\"RS_ROOT\").unwrap();"]
    warnings.simplefilter("ignore")
    cwd0 = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        systems = [l for l in lvm_cfg[4:4 + int(lvm_cfg[3])] if float(l.split()[0]) < 7000]
        cfg_path = str(tmp / "auto_ssp_LVM_optical.config")
        Path(cfg_path).write_text("\n".join(lvm_cfg[:3] + [str(len(systems))] + systems + lvm_cfg[4 + int(lvm_cfg[3]):]) + "\n")
        for ci, c in enumerate(cases):
            keep = (wl0 >= 3600.0) & (wl0 <= (7350.0 if c["lib"][0] == "miles" else 6950.0))
            wl = wl0[keep]
            flux, ef = F[c["fib"]][keep] * c["scale"], E[c["fib"]][keep].copy()
            bad = ~(np.isfinite(flux) & np.isfinite(ef))
            flux[bad], ef[bad] = 0.0, 1.0
            cols = [np.arange(wl.size), wl, flux] + ([ef ** 2 if c["var"] else ef] if c["cols"] == 4 else [])
            spec = tmp / f"spec{ci}.txt"
            np.savetxt(spec, np.column_stack(cols), fmt="%.10g")
            for side in ("py", "rs"):
                (tmp / f"{side}{ci}").mkdir()
            buf = io.StringIO()
            nl = None if c["lib"][1] is None else LIB[c["lib"][1]]
            try:
                os.chdir(tmp / f"py{ci}")
                with contextlib.redirect_stdout(buf), np.errstate(all="ignore"):
                    lv = c.get("mod") == "lvmdap"
                    xkw = {} if lv else {"lvmdap_dir": ref.rstrip("/")}
                    if c["wrapper"]:
                        ({"single": art.auto_ssp_elines_single, "rnd": art.auto_ssp_elines_rnd} if lv else
                         {"single": auto_ssp_elines_single, "rnd": auto_ssp_elines_rnd})[c["wrapper"]](str(spec), LIB[c["lib"][0]], "out.txt", cfg_path, plot=0, ssp_nl_fit_file=nl,
                                               sigma_inst=c["sigma_inst"], mask_list=sky_mask, w_min=3700, w_max=6900, nl_w_min=3750,
                                               nl_w_max=4700, elines_mask_file=el_file, input_redshift=c["rs"][0], delta_redshift=c["rs"][1],
                                               min_redshift=c["rs"][2], max_redshift=c["rs"][3], input_sigma=c["ss"][0], delta_sigma=c["ss"][1],
                                               min_sigma=c["ss"][2], max_sigma=c["ss"][3], input_AV=c["avs"][0], delta_AV=c["avs"][1],
                                               min_AV=c["avs"][2], max_AV=c["avs"][3], seed=c["seed"], **xkw)
                    else:
                        (art.auto_ssp_spec if lv else auto_ssp_spec)(str(spec), LIB[c["lib"][0]], "out.txt", cfg_path, variance_error_column=c["var"], nl_ssp_models_file=nl,
                                      instrumental_dispersion=c["sigma_inst"], wl_range=[3700, 6900], nl_wl_range=[3750, 4700],
                                      mask_list=sky_mask, elines_mask_file=el_file, redshift_set=list(c["rs"]), losvd_set=list(c["ss"]),
                                      AV_set=list(c["avs"]), fit_gas=c["fit_gas"], single_ssp=c["single"], plot=0, seed=c["seed"],
                                      verbose=c["verbose"], **xkw)
                res = [0.0]
            except Exception as ex:
                res = [-7.0, float(ERRS.index(type(ex).__name__))]
            finally:
                os.chdir(cwd0)
            res.append(np.random.random_sample())
            want.append(res); outs.append(buf.getvalue()); pyfiles.append(files(tmp / f"py{ci}"))
            lit = lambda t: "Some([" + ",".join(f"pn(Some({float(v)!r}),{str(isinstance(v, int)).lower()})" for v in t) + "])"
            mrows = ",".join(f"vec![{float(a)!r},{float(b)!r}]" for a, b in sky_mask)
            code.append(f"""{{println!("@@CASE{ci}"); std::env::set_current_dir(format!("{{root}}/rs{ci}")).unwrap();
 let mut rng=LegacyRandomState::new(0); let mut res:Vec<f64>=Vec::new();
 let mut a=SspSpecArgs::new(PathBuf::from({json.dumps(str(spec))}),PathBuf::from({json.dumps(LIB[c['lib'][0]])}),"out.txt",PathBuf::from({json.dumps(cfg_path)}));
 a.variance_error_column={str(c['var']).lower()}; a.nl_ssp_models_file={'None' if nl is None else f'Some(PathBuf::from({json.dumps(nl)}))'};
 a.instrumental_dispersion=Some({float(c['sigma_inst'])!r}); a.wl_range=Some([Some(3700.0),Some(6900.0)]); a.nl_wl_range=Some([Some(3750.0),Some(4700.0)]);
 a.mask_list=Some(MaskList::Array(Table::Rows(vec![{mrows}]))); a.elines_mask_file=Some(PathBuf::from({json.dumps(el_file)}));
 a.redshift_set={lit(c['rs'])}; a.losvd_set={lit(c['ss'])}; a.av_set={lit(c['avs'])}; a.fit_gas={str(c['fit_gas']).lower()};
 a.single_ssp={str(c['single'] or c['wrapper'] == 'single').lower()}; a.plot=Some(0); a.seed={'None' if c['seed'] is None else f"Some({c['seed']})"};
 a.verbose={0 if c['wrapper'] else c['verbose']}; a.lvmdap_dir=Some({json.dumps(ref.rstrip('/'))}.into()); a.argv0="/usr/local/bin/auto_ssp_elines_rnd.py".into();
 match {'auto_rsp_tools_auto_ssp_spec' if c.get('mod') == 'lvmdap' else 'auto_ssp_spec'}(&mut rng,&a,{NOW!r}) {{Ok(_)=>res.push(0.0), Err(x)=>{{res=vec![-7.0, ecode(&format!("{{x:?}}"))];}}}}
 res.push(rng.random_sample()); o.push(res.len() as f64); o.extend(res);}}""")
        code.append("println!(\"@@END\"); std::fs::write(std::env::var(\"OUT_BIN\").unwrap(), o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();}")
        os.environ["OUT_BIN"] = str(tmp / "out.bin")
        os.environ["RS_ROOT"] = str(tmp)
        with native_driver(None, "\n".join(code)) as run:
            sout = run(b"").decode()
        got = np.fromfile(tmp / "out.bin")
        rsfiles = [files(tmp / f"rs{ci}") for ci in range(len(cases))]
    parts = sout.split("@@CASE")[1:]
    q, bad, refused, nfiles, kinds = 0, 0, 0, 0, {}
    for ci, w in enumerate(want):
        ng = int(got[q]); gv = got[q + 1:q + 1 + ng]; q += 1 + ng
        so = parts[ci].split("\n", 1)[1].replace("@@END\n", "")
        if gv[0] == -7.0 and gv[1] in (-8.0, -9.0):
            refused += 1; print(f"case {ci}: refused by Rust"); continue
        wv = np.array(w)
        if not (wv.size == gv.size and np.array_equal(wv.view(np.int64), gv.view(np.int64))):
            bad += 1; print(f"case {ci}: MISMATCH py {wv} rs {gv}")
        if so != outs[ci]:
            bad += 1
            import difflib
            print(f"case {ci}: STDOUT differs\n" + "\n".join(list(difflib.unified_diff(outs[ci].splitlines(), so.splitlines(), "py", "rs", lineterm="", n=1))[:30]))
        if pyfiles[ci].keys() != rsfiles[ci].keys():
            bad += 1; print(f"case {ci}: FILES py {sorted(pyfiles[ci])} rs {sorted(rsfiles[ci])}")
        else:
            for k in pyfiles[ci]:
                if pyfiles[ci][k] != rsfiles[ci][k]:
                    bad += 1; print(f"case {ci}: file {k} differs ({len(pyfiles[ci][k])}/{len(rsfiles[ci][k])} bytes)")
            nfiles += len(pyfiles[ci])
        key_ = "ok" if w[0] == 0.0 else ERRS[int(w[1])]
        kinds[key_] = kinds.get(key_, 0) + 1
    assert bad == 0, f"{bad} mismatches"
    print(f"pyFIT3D + auto_rsp_tools auto_ssp_spec/auto_ssp_elines_single/auto_ssp_elines_rnd: {len(cases) - refused} cases ({kinds}), {nfiles} files byte-identical, "
          f"RNG state and stdout identical; {refused} refused")


if __name__ == "__main__":
    main()
