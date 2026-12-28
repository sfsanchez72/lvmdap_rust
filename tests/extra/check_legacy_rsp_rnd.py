"""Replay the pinned legacy _cmdline auto_rsp_elines_rnd copies (dap_v120.py, whose AST dap.251218/dap.back/dap_joshua
share, sim_spec_rsp.py, and the identical dap.231118.py/dap.231124.py copies, which call the pyFIT3D
auto_ssp_elines_single_main with sps_class=StellarSynthesis) end to end on real LVM fibres against src/legacy_rsp_rnd.rs.

Paths: predefined config, emission-line autodetection (config_file None) with and without refine_gas, the refinement
on the stellar-subtracted residual, delta_redshift 0 (no crossmatch redshift search), out_path None (cwd), fit_gas
False, below the S/N cut, the SPS_master chain, sim_spec_rsp (lvmdap_dir), and a None-redshift-bound detection
(TypeError in the reference, refused by Rust), and the default plot=None (TypeError in _fit_AV's `self.plot > 0`).

Compared bit for bit: the final state (check_rsp_single_main.describe), whether the returned object is the master,
stdout, every file written in the case directory (directory replaced by <D>), and the next np.random draw.
Usage: check_legacy_rsp_rnd.py REF
"""
import contextlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits

from check_wls import native_driver, reference
import check_rsp_single_main as rsm
from check_rsp_single_main import LIB, ERRS, describe, RUST_HEAD


def namespace_full(ref):
    """The check_rsp_single_main namespace plus the detection and writer functions the legacy wrapper calls."""
    from copy import deepcopy
    from os.path import basename, isfile
    from scipy.interpolate import interp1d
    import itertools, types
    g = rsm.namespace(ref)
    g.update({"sys": sys, "isfile": isfile, "basename": basename, "copy": deepcopy, "deepcopy": deepcopy, "fits": fits,
              "interp1d": interp1d, "__c__": 299792.458, "__mask_elines_window__": 4, "__selected_R_V__": 3.1,
              "__selected_extlaw__": "CCM", "__shift_convolve_lnwl_frac__": 5, "__sigma_to_FWHM__": 2 * (2 * np.log(2)) ** 0.5,
              "_STATS_POS": {"mean": 0, "pRMS": 1, "median": 2, "min": 3, "max": 4, "adev": 5, "RMS": 6}, "_figsize_default": (5, 3), "_plot_dpi": 100})
    reference(ref, "lvmdap/pyFIT3D/common/io.py", {"print_verbose", "sel_waves", "trim_waves"}, g)
    reference(ref, "lvmdap/pyFIT3D/common/stats.py", {"pdl_stats", "WLS_invmat", "calc_chi_sq", "convolve_sigma", "shift_convolve",
                                                      "smooth_ratio", "median_filter", "median_box", "hyperbolic_fit_par", "round_up_to_odd"}, g)
    reference(ref, "lvmdap/pyFIT3D/modelling/dust.py", {"Cardelli_extlaw", "Calzetti_extlaw", "calc_extlaw", "spec_apply_dust"}, g)
    reference(ref, "lvmdap/modelling/ingredients.py", {"StellarModels"}, g)
    reference(ref, "lvmdap/pyFIT3D/common/auto_ssp_tools.py", {"ConfigAutoSSP"}, g)
    reference(ref, "lvmdap/pyFIT3D/modelling/stellar.py", {"_fit_WLS_invmat", "_fit_WLS_invmat_default", "_sigma_profile_error", "StPopSynt"}, g)
    reference(ref, "lvmdap/modelling/synthesis.py", {"StellarSynthesis"}, g)
    reference(ref, "lvmdap/dap_tools.py", {"binArray", "bin1D"}, g)
    reference(ref, rsm.TOOLS, {"guide_vel", "guide_sigma", "fit_elines_main"}, g)
    g.update({"__verbose__": 0, "itertools": itertools, "io": io, "os": os})
    reference(ref, "lvmdap/modelling/auto_rsp_tools.py", {"auto_rsp_elines_single_main"}, g)
    g.update({"__selected_half_range_sysvel_auto_ssp__": 120, "__selected_half_range_wl_auto_ssp__": 50, "__n_Monte_Carlo__": 20})
    from astropy.table import Table
    g["Table"] = Table
    dap_tools = types.ModuleType("lvmdap.dap_tools")
    dg = dap_tools.__dict__
    dg.update({"np": np})
    reference(ref, "lvmdap/dap_tools.py", {"median_fit_spectrum"}, dg)
    from scipy.interpolate import UnivariateSpline
    dg["UnivariateSpline"] = UnivariateSpline
    sys.modules["lvmdap.dap_tools"] = dap_tools
    # detect_create_ConfigEmissionModel (as check_gas_config.py) and the pyFIT3D io writers (as check_pyio.py)
    g.update({"getcwd": os.getcwd, "abspath": os.path.abspath, "join": os.path.join})
    reference(ref, "lvmdap/pyFIT3D/common/stats.py", {"median_filter"}, g)
    g["st_median_filter"] = g["median_filter"]
    reference(ref, "lvmdap/pyFIT3D/common/tools.py", {"peak_finder", "list_eml_compare"}, g)
    reference(ref, rsm.TOOLS, {"create_ConfigEmissionModel", "detect_create_ConfigEmissionModel"}, g)
    reference(ref, "lvmdap/pyFIT3D/common/io.py", {"create_emission_lines_mask_file_from_list", "create_emission_lines_file_from_list",
                                                   "create_ConfigAutoSSP_from_lists"}, g)
    return g


def dump_dir(d):
    out = []
    for p in sorted(Path(d).rglob("*")):
        if p.is_file():
            out.append(f"== {p.relative_to(d)}\n" + p.read_text().replace(str(d), "<D>"))
    return "\n".join(out)


def main():
    ref = sys.argv[1]
    g = namespace_full(ref)
    variants = {}
    reference(ref, "lvmdap/pyFIT3D/common/auto_ssp_tools.py", {"auto_ssp_elines_single_main"}, g)
    for key, rel in (("V120", "lvmdap/_cmdline/dap_v120.py"), ("Sim", "lvmdap/_cmdline/sim_spec_rsp.py"),
                     ("Old", "lvmdap/_cmdline/dap.231118.py"), ("Old24", "lvmdap/_cmdline/dap.231124.py")):
        lg = dict(g)
        reference(ref, rel, {"auto_rsp_elines_rnd"}, lg)
        variants[key] = lg["auto_rsp_elines_rnd"]
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    F = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)
    E = np.asarray(fits.getdata(data / "e_m_lvmSCFrame-00006109.fits"), float)
    wl = 3600.0 + 0.5 * np.arange(F.shape[1])
    el_file = str(Path(ref) / "_legacy/emission_lines_strong.LVM")
    sky_mask = np.loadtxt(Path(ref) / "_legacy/mask_bands_LVM_sky.txt", ndmin=2)
    P = dict(var="V120", rs=(0.0, 0.00005, -0.0003, 0.0003), ss=(1, 5, 0.1, 30), avs=(0, 0.1, 0.0, 2.5), w=(3500, 10000),
             nl=(3750, 4200), sigma_inst=0.01, lib=("36", "36"), fib=0, cfg=True, refine=False, fit_gas=True, sigma_gas=None,
             out=True, sn_cut=2, master=None, plot=0, seed=1)
    cases = [dict(P), dict(P, cfg=False, seed=2), dict(P, cfg=False, refine=True, fib=1, seed=3),
             dict(P, refine=True, rs=(0.0, 0, -0.0003, 0.0003), seed=4), dict(P, cfg=False, refine=True, out=False, seed=5),
             dict(P, var="Sim", cfg=False, refine=True, sigma_gas=2.0, seed=6), dict(P, fit_gas=False, seed=7),
             dict(P, cfg=False, refine=True, sn_cut=1e9, seed=8), dict(P, fib=1, master=dict(refine=True, fib=0), seed=9),
             dict(P, cfg=False, rs=(0.0, 0.00005, None, 0.0003), seed=10), dict(P, lib=("4", "36"), sigma_inst=None, cfg=False, seed=11),
             dict(P, plot=None, seed=12),
             # dap.231118 / dap.231124: pyFIT3D auto_ssp_elines_single_main(sps_class=StellarSynthesis), no SN_CUT/SPS_master
             dict(P, var="Old", seed=13), dict(P, var="Old", cfg=False, seed=14), dict(P, var="Old", cfg=False, refine=True, fib=1, seed=15),
             dict(P, var="Old", refine=True, rs=(0.0, 0, -0.0003, 0.0003), seed=16), dict(P, var="Old", fit_gas=False, seed=17),
             dict(P, var="Old", cfg=False, refine=True, out=False, seed=18), dict(P, var="Old", lib=("4", "36"), sigma_inst=None, cfg=False, seed=19),
             dict(P, var="Old", cfg=False, rs=(0.0, 0.00005, None, 0.0003), seed=20), dict(P, var="Old", plot=None, seed=21),
             dict(P, var="Old24", cfg=False, refine=True, seed=22)]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cfg_path = tmp / "auto_ssp_LVM.config"
        cfg_path.write_text((Path(ref) / "_legacy/auto_ssp_LVM.config").read_text().replace("../_legacy/", ref.rstrip("/") + "/_legacy/"))
        want, outs, files = [], [], []
        code = [RUST_HEAD, "use lvmdap_rs::legacy_rsp_rnd::*;",
                "fn dump(d:&Path)->String{ let mut v:Vec<PathBuf>=Vec::new(); fn walk(p:&Path,v:&mut Vec<PathBuf>){ for e in std::fs::read_dir(p).unwrap() { let e=e.unwrap().path(); if e.is_dir() {walk(&e,v);} else {v.push(e);} } } walk(d,&mut v);"
                " v.sort_by(|a,b| a.to_str().unwrap().cmp(b.to_str().unwrap())); v.iter().map(|p| format!(\"== {}\\n{}\", p.strip_prefix(d).unwrap().display(), std::fs::read_to_string(p).unwrap().replace(d.to_str().unwrap(),\"<D>\"))).collect::<Vec<_>>().join(\"\\n\") }",
                "fn main(){let mut o:Vec<f64>=Vec::new(); let argv0=std::env::var(\"ARGV0\").unwrap(); let home=std::env::current_dir().unwrap();"]
        home = os.getcwd()
        o = lambda v: "None" if v is None else f"Some({float(v)!r})"
        lit = lambda t: "[" + ",".join("None" if v is None else f"pn(Some({float(v)!r}),{str(isinstance(v, int)).lower()})" for v in t) + "]"
        mrows = ",".join(f"vec![{float(a)!r},{float(b)!r}]" for a, b in sky_mask)
        if os.environ.get("LEGACY_CASES"):
            cases = [cases[int(k)] for k in os.environ["LEGACY_CASES"].split(",")]
        for ci, c in enumerate(cases):
            pyd, rsd = tmp / "py" / str(ci), tmp / "rs" / str(ci)
            pyd.mkdir(parents=True); rsd.mkdir(parents=True)
            fibs = [c["fib"]] + ([c["master"]["fib"]] if c["master"] else [])
            specs = []
            for k, fb in enumerate(fibs):
                fl, ef = F[fb].copy(), E[fb].copy()
                bad = ~(np.isfinite(fl) & np.isfinite(ef)); fl[bad], ef[bad] = 0.0, 0.0
                if k == 1:
                    fl = 0.9 * fl
                specs.append((fl, ef))
                np.r_[fl, ef].tofile(tmp / f"c{ci}_{k}.bin")
            def kw(cc, d):
                return dict(config_file=str(cfg_path) if cc["cfg"] else None, ssp_nl_fit_file=LIB[c["lib"][1]], sigma_inst=c["sigma_inst"],
                            mask_list=sky_mask, w_min=c["w"][0], w_max=c["w"][1], nl_w_min=c["nl"][0], nl_w_max=c["nl"][1],
                            elines_mask_file=el_file, fit_gas=c["fit_gas"], refine_gas=cc["refine"],
                            input_redshift=c["rs"][0], delta_redshift=c["rs"][1], min_redshift=c["rs"][2], max_redshift=c["rs"][3],
                            input_sigma=c["ss"][0], delta_sigma=c["ss"][1], min_sigma=c["ss"][2], max_sigma=c["ss"][3],
                            sigma_gas=c["sigma_gas"], input_AV=c["avs"][0], delta_AV=c["avs"][1], min_AV=c["avs"][2], max_AV=c["avs"][3],
                            out_path=str(d) if c["out"] else None, plot=c["plot"],
                            **({} if c["var"].startswith("Old") else {"SN_CUT": c["sn_cut"]}),
                            **({"lvmdap_dir": ref.rstrip("/")} if c["var"] == "Sim" else {}))
            fn = variants[c["var"]]
            buf = io.StringIO()
            res = []
            np.random.seed(c["seed"])
            os.chdir(pyd)
            try:
                with contextlib.redirect_stdout(buf), np.errstate(all="ignore"):
                    cf, S = fn(wl, specs[0][0], specs[0][1], LIB[c["lib"][0]], f"s{ci}", **kw(c, pyd))
                    same = 0.0
                    if c["master"]:
                        cf2, S2 = fn(wl, specs[1][0], specs[1][1], LIB[c["lib"][0]], f"m{ci}", SPS_master=S, **kw(dict(c, **c["master"]), pyd))
                        same = 1.0 if S2 is S else 0.0
                        S = S2
                    assert cf is S.config or c["master"]
                res.append(0.0); res.append(same)
                describe(S, res)
                np.asarray(S.spectra["model_ssp_min"], float).tofile(tmp / f"py_model{ci}.bin")
            except Exception as ex:
                if os.environ.get("LEGACY_DEBUG"):
                    import traceback; traceback.print_exc()
                res = [-7.0, float(ERRS.index(type(ex).__name__))]
            finally:
                os.chdir(home)
            res.append(np.random.random_sample())
            want.append(res); outs.append(buf.getvalue()); files.append(dump_dir(pyd))

            def rargs(cc, label):
                return f"""{{ let mut b=RspSingleArgs::new(PathBuf::from({json.dumps(LIB[c['lib'][0]])}),PathBuf::new(),"NOT_USED");
  b.ssp_nl_fit_file=Some(PathBuf::from({json.dumps(LIB[c['lib'][1]])})); b.sigma_inst={o(c['sigma_inst'])};
  b.w_min=Some({float(c['w'][0])!r}); b.w_max=Some({float(c['w'][1])!r}); b.nl_w_min={o(c['nl'][0])}; b.nl_w_max={o(c['nl'][1])};
  b.elines_mask_file=Some(PathBuf::from({json.dumps(el_file)})); b.mask_list=Some(MaskList::Array(Table::Rows(vec![{mrows}])));
  b.redshift_set={lit(c['rs'])}; b.sigma_set={lit(c['ss'])}; b.av_set={lit(c['avs'])}; b.fit_gas={str(c['fit_gas']).lower()};
  b.sn_cut={float(c['sn_cut'])!r}; b.argv0=argv0.clone(); b.plot={'None' if c['plot'] is None else 'Some(' + str(c['plot']) + ')'};
  LegacyRndArgs{{ base:b, config_file:{'Some(PathBuf::from(' + json.dumps(str(cfg_path)) + '))' if cc['cfg'] else 'None'}, spaxel_id:{json.dumps(label)}.to_string(),
   refine_gas:{str(cc['refine']).lower()}, sigma_gas:{o(c['sigma_gas'])}, out_path:{'Some(rsd.clone())' if c['out'] else 'None'},
   lvmdap_dir:{'Some(' + json.dumps(ref.rstrip('/')) + '.to_string())' if c['var'] == 'Sim' else 'None'} }} }}"""
            mcode = ""
            if c["master"]:
                mcode = f"""let m2=rd({json.dumps(str(tmp / f'c{ci}_1.bin'))}); let (f2,e2)=(&m2[..n],&m2[n..]); let a2={rargs(dict(c, **c['master']), f'm{ci}')};
  match legacy_auto_rsp_elines_rnd(&mut rng,LegacyRnd::{c['var']},w,f2,e2,&a2,Some(&mut s))? {{ None=>{{same=1.0;}}, Some(t)=>{{s=t;}} }}"""
            code.append(f"""{{println!("@@CASE{ci}"); let rsd=PathBuf::from({json.dumps(str(rsd))}); std::env::set_current_dir(&rsd).unwrap();
 let v=rd({json.dumps(str(tmp / f'c{ci}_0.bin'))}); let n={len(wl)}; let w=&rd({json.dumps(str(tmp / 'wl.bin'))})[..];
 let (f,e)=(&v[..n],&v[n..2*n]); let mut rng=LegacyRandomState::new({c['seed']}); let mut res:Vec<f64>=Vec::new();
 let r=(|| -> Result<(StellarSynthesis,f64),SynthError> {{ let a={rargs(c, f's{ci}')}; let mut same=0.0;
  let mut s=legacy_auto_rsp_elines_rnd(&mut rng,LegacyRnd::{c['var'][:3] if c['var'].startswith('Old') else c['var']},w,f,e,&a,None)?.unwrap();
  {mcode}
  Ok((s,same)) }})();
 std::env::set_current_dir(&home).unwrap();
 match r {{ Ok((s,same))=>{{res.push(0.0); res.push(same); describe(&s,&mut res);
   std::fs::write({json.dumps(str(tmp / f'rs_model{ci}.bin'))}, s.spectra.as_ref().unwrap().model_ssp_min.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();}},
   Err(SynthError::Unsupported(x))=>{{eprintln!("case {ci} unsupported: {{x}}"); res=vec![-7.0,-9.0];}}, Err(x)=>{{res=vec![-7.0, ecode(&format!("{{x:?}}"))];}} }}
 println!("@@END"); println!("@@FILES\\n{{}}", dump(&rsd));
 res.push(rng.random_sample()); o.push(res.len() as f64); o.extend(res);}}""")
        np.asarray(wl, float).tofile(tmp / "wl.bin")
        code.append("std::fs::write(std::env::var(\"OUT_BIN\").unwrap(), o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();}")
        os.environ["OUT_BIN"] = str(tmp / "out.bin")
        os.environ["ARGV0"] = sys.argv[0]
        with native_driver(None, "\n".join(code)) as run:
            sout = run(b"").decode()
        got = np.fromfile(tmp / "out.bin")
        parts = sout.split("@@CASE")[1:]
        q, bad, refused, nvals, kinds = 0, 0, 0, 0, {}
        for ci, w in enumerate(want):
            ng = int(got[q]); gv = got[q + 1:q + 1 + ng]; q += 1 + ng
            body = parts[ci].split("\n", 1)[1]
            so, rest = body.split("@@END\n", 1)
            fs = rest.split("@@FILES\n", 1)[1].rsplit("\n", 1)[0] if "@@FILES\n" in rest else ""
            fs = fs.replace(str(tmp / "rs" / str(ci)), "<D>")
            if gv[0] == -7.0 and gv[1] == -9.0:
                refused += 1
                print(f"case {ci}: refused by Rust; reference {'ok' if w[0] == 0.0 else ERRS[int(w[1])]}")
                continue
            wv = np.array(w)
            if not (wv.size == gv.size and np.array_equal(wv.view(np.int64), gv.view(np.int64))):
                bad += 1
                k = next((i for i in range(min(wv.size, gv.size)) if wv[i:i+1].view(np.int64)[0] != gv[i:i+1].view(np.int64)[0]), None)
                print(f"case {ci}: MISMATCH sizes {wv.size}/{gv.size} first diff at {k}: py {wv[max(0,(k or 0)-2):(k or 0)+3]} rs {gv[max(0,(k or 0)-2):(k or 0)+3]}")
            if so != outs[ci]:
                bad += 1
                import difflib
                print(f"case {ci}: STDOUT differs\n" + "\n".join(list(difflib.unified_diff(outs[ci].splitlines(), so.splitlines(), "py", "rs", lineterm="", n=1))[:40]))
            if fs != files[ci]:
                bad += 1
                import difflib
                print(f"case {ci}: FILES differ\n" + "\n".join(list(difflib.unified_diff(files[ci].splitlines(), fs.splitlines(), "py", "rs", lineterm="", n=1))[:40]))
            nvals += wv.size
            key_ = "ok" if w[0] == 0.0 else ERRS[int(w[1])]
            kinds[key_] = kinds.get(key_, 0) + 1
            print(f"case {ci}: {key_}, {wv.size} values, {len(files[ci])} file bytes")
            tsv_dir = os.environ.get("LEGACY_TSV_DIR")
            if tsv_dir and key_ == "ok" and (tmp / f"py_model{ci}.bin").is_file():
                # optional figure input: the best-fit stellar model spectrum, Python and Rust, every 4th pixel
                pm, rm = np.fromfile(tmp / f"py_model{ci}.bin"), np.fromfile(tmp / f"rs_model{ci}.bin")
                with open(Path(tsv_dir) / f"model_ssp_min_case{ci}.tsv", "w") as fh:
                    fh.write("# python\trust (model_ssp_min, every 4th pixel)\n")
                    for a_, b_ in zip(pm[::4], rm[::4]):
                        fh.write(f"{float(a_)!r}\t{float(b_)!r}\n")
    print(f"legacy auto_rsp_elines_rnd (dap_v120 / sim_spec_rsp / dap.231118 / dap.231124): {len(cases)} cases ({kinds}), {nvals} values, state, RNG, stdout and files "
          f"{'identical' if bad == 0 else 'DIFFER'}; {refused} refused; {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
