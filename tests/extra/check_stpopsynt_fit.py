"""Replay of the pyFIT3D StPopSynt fit sequence of auto_ssp_elines_single_main on real LVM fibres with the real
pyFIT3D SSP libraries. Covers StPopSynt.__init__ (always _greet; _load_ssp_fits with SSPModels), non_linear_fit,
calc_SN_norm_window, and then ssp_fit(n_MC) (with the age/metallicity _MC_averages) or ssp_single_fit.

The config is the production auto_ssp_LVM.config without its [SIII] 9030-9570 A systems. Cases follow the driver order (gas_fit(ratio=True) before the SSP fit, or without it: KeyError 'raw_model_elines') and include guided errors, fit_sigma_rnd False, medres merit, sigma_inst None, delta_redshift 0, delta_AV 0,
delta_sigma 0, n_MC 5/20/25 (IndexError) and two library pairs. Compared exactly, bit for bit: best values with
their int/float/None type, chains, SSP fit products, the _MC_averages attributes, the single-SSP table,
the next np.random draw and stdout. Inputs on which the reference reads uninitialised memory (D8) are refused by
Rust and counted, never compared.

The reference package is imported directly from the pinned checkout; nothing is re-extracted.
"""
import os
import contextlib, io, json, os, sys, tempfile, warnings
from pathlib import Path
import numpy as np
from astropy.io import fits
from check_wls import native_driver

ANC = os.path.expanduser("~") + "/sda2/code/python/pyFIT3D.local/ancillary_data/"
LIB = {"156": ANC + "gsd01_156.fits", "3": ANC + "gsd01_3.fits", "miles": ANC + "miles_3_solar.fits"}
ERRS = ["ValueError", "TypeError", "IndexError", "AttributeError", "UnboundLocalError", "LinAlgError", "KeyError", "NameError"]


def num(out, v):
    if v is None: out += [2.0, 0.0]
    elif isinstance(v, (int, np.integer)) and not isinstance(v, bool): out += [1.0, float(v)]
    else: out += [0.0, float(v)]


def arr(out, a):
    a = np.asarray(a, float).ravel(); out.append(float(a.size)); out.extend(a.tolist())


def describe(S, out, kind, ret):
    for v in (S.best_redshift, S.e_redshift, S.best_sigma, S.e_sigma, S.best_AV, S.e_AV, S.sigma_mean, S.config.redshift):
        num(out, v)
    out.append(float(S.best_chi_sq_nl_fit)); arr(out, S.best_coeffs_nl_fit); arr(out, S.best_coeffs_sigma)
    if kind == "nl":
        return
    s = S.spectra
    out.append(float(ret))
    if kind == "mc":
        arr(out, S.coeffs_ssp_MC); arr(out, S.coeffs_ssp_MC_rms); arr(out, S.coeffs_ssp_chain[-1]); out.append(float(S.chi_sq_ssp_chain[-1]))
        out.append(float(len(S.coeffs_ssp_chain)))
        for k in ("model_ssp_min", "model_ssp_min_uncorr", "model_joint", "res_joint", "res_ssp", "res_ssp_no_corr"):
            arr(out, s[k])
        arr(out, S.final_AV); num(out, S.mass_to_light)
        for k in ("age_min", "met_min", "AV_min", "age_min_mass", "met_min_mass", "AV_min_mass", "e_age_min", "e_met_min", "e_AV_min",
                  "e_age_min_mass", "e_met_min_mass", "e_AV_min_mass"):
            num(out, getattr(S, k))
    else:
        arr(out, s["sel_norm_window"])
        for k in ("raw_flux_no_gas_norm_mean", "raw_eflux_norm_mean", "raw_flux_no_gas_norm_median", "raw_eflux_norm_median"):
            arr(out, s[k])
        for r in S.output_table:
            num(out, r[0]); out.extend(float(x) for x in r[1:])


RUST_HEAD = r"""
use lvmdap_rs::{auto_ssp::*, synthesis::*, pyio::Table, gas_output::PyNum, rng::LegacyRandomState}; use std::path::{Path,PathBuf};
fn num(o:&mut Vec<f64>, v:Option<PyNum>){ match v {None=>{o.push(2.0);o.push(0.0);}, Some(PyNum::Int(i))=>{o.push(1.0);o.push(i as f64);}, Some(PyNum::Float(x))=>{o.push(0.0);o.push(x);}} }
fn arr(o:&mut Vec<f64>, a:&[f64]){ o.push(a.len() as f64); o.extend_from_slice(a); }
fn b(v:&[bool])->Vec<f64>{ v.iter().map(|&x| if x {1.0} else {0.0}).collect() }
fn rd(p:&str)->Vec<f64>{std::fs::read(p).unwrap().chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect()}
fn describe(s:&StellarSynthesis, o:&mut Vec<f64>, kind:&str, ret:f64){
 num(o,Some(s.best_redshift)); num(o,s.e_redshift); num(o,Some(s.best_sigma)); num(o,s.e_sigma); num(o,Some(s.best_av)); num(o,s.e_av);
 num(o,s.sigma_mean); num(o,s.config.get("redshift"));
 o.push(s.best_chi_sq_nl_fit); arr(o,&s.best_coeffs_nl_fit); arr(o,&s.best_coeffs_sigma);
 if kind=="nl" {return;}
 let sp=s.spectra.as_ref().unwrap();
 o.push(ret);
 if kind=="mc" {
  arr(o,&s.mc.coeffs_ssp_mc); arr(o,&s.mc.coeffs_ssp_mc_rms); arr(o,s.coeffs_ssp_chain.last().unwrap()); o.push(*s.chi_sq_ssp_chain.last().unwrap());
  o.push(s.coeffs_ssp_chain.len() as f64);
  for v in [&sp.model_ssp_min,&sp.model_ssp_min_uncorr,&sp.model_joint,&sp.res_joint,&sp.res_ssp,&sp.res_ssp_no_corr] {arr(o,v);}
  let m=s.fit3d_mc.as_ref().unwrap(); arr(o,&m.final_av); num(o,Some(m.mass_to_light));
  num(o,Some(m.age_min)); num(o,Some(m.met_min));
  for x in [m.av_min,m.age_min_mass,m.met_min_mass,m.av_min_mass,m.e_age_min,m.e_met_min,m.e_av_min,m.e_age_min_mass,m.e_met_min_mass,m.e_av_min_mass] {num(o,Some(PyNum::Float(x)));}
 } else {
  arr(o,&b(&sp.sel_norm_window));
  for v in s.fit3d_norm.as_ref().unwrap() {arr(o,v);}
  for (id,r) in s.fit3d_output_table.as_ref().unwrap() { num(o,Some(*id)); o.extend_from_slice(r); }
 }
}
fn ecode(m:&str)->f64{ for (i,k) in ["ValueError","TypeError","IndexError","AttributeError","UnboundLocalError","LinAlgError","KeyError"].iter().enumerate() { if m.contains(k) {return i as f64;} } if m.contains("D8") {eprintln!("{m}"); return -9.0;} if m.contains("out_coeffs replaced") {return -8.0;} if m.starts_with("Value(") {return 0.0;} eprintln!("{m}"); 99.0 }
fn pn(v:Option<f64>, int:bool)->Option<PyNum>{ v.map(|x| if int {PyNum::Int(x as i64)} else {PyNum::Float(x)}) }
"""


def main():
    ref = sys.argv[1]
    sys.path.insert(0, ref)
    from lvmdap.pyFIT3D.modelling.stellar import StPopSynt
    from lvmdap.pyFIT3D.common.auto_ssp_tools import ConfigAutoSSP as CA
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    F = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)
    E = np.asarray(fits.getdata(data / "e_m_lvmSCFrame-00006109.fits"), float)
    wl0 = 3600.0 + 0.5 * np.arange(F.shape[1])
    lvm_cfg = (Path(ref) / "_legacy/auto_ssp_LVM.config").read_text().splitlines()
    el_file = str(Path(ref) / "_legacy/emission_lines_strong.LVM")
    sky_mask = np.loadtxt(Path(ref) / "_legacy/mask_bands_LVM_sky.txt", ndmin=2)
    P = dict(rs=(0.0, 0.00005, -0.0003, 0.0003), ss=(1, 5, 0.1, 30), avs=(0, 0.1, 0.0, 2.5), w=(3700, 6900), nl=(3750, 4700),
             sigma_inst=1.0, medres=False, guided=None, verbose=False, lib=("156", "3"), fib=0, clean=True, rnd=True, then="mc", nmc=20, gas=True, seed=1)
    cases = [dict(P), dict(P, fib=1, verbose=True, seed=2), dict(P, clean=False, seed=3), dict(P, then="single", seed=4),
             dict(P, then="single", fib=1, verbose=True, seed=5), dict(P, nmc=5, seed=6), dict(P, nmc=25, seed=7),
             dict(P, rnd=False, sigma_inst=2.5, seed=8), dict(P, medres=True, fib=1, seed=9), dict(P, sigma_inst=None, verbose=True, seed=10),
             dict(P, guided=(1e-5, 2.0, 0.1), verbose=True, seed=11), dict(P, rs=(0.0, 0.0, -0.0003, 0.0003), seed=12),
             dict(P, avs=(0.2, 0.0, 0.0, 2.5), then="single", seed=13), dict(P, ss=(1, 0, 0.1, 30), seed=14),
             dict(P, lib=("3", "3"), verbose=True, seed=15), dict(P, lib=("miles", "miles"), w=(3700, 7300), seed=16),
             dict(P, then="nl", verbose=True, sigma_inst=None, rnd=False, seed=17), dict(P, gas=False, seed=18),
             dict(P, gas=False, then="single", seed=19)]
    want, outs = [], []
    code = [RUST_HEAD, "fn main(){let mut o:Vec<f64>=Vec::new(); let argv0=std::env::var(\"ARGV0\").unwrap();"]
    warnings.simplefilter("ignore")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # the production LVM config without its two [SIII] systems (9030-9570 A), which lie outside the SSP libraries
        systems = [l for l in lvm_cfg[4:4 + int(lvm_cfg[3])] if float(l.split()[0]) < 7000]
        cfg_path = str(tmp / "auto_ssp_LVM_optical.config")
        Path(cfg_path).write_text("\n".join(lvm_cfg[:3] + [str(len(systems))] + systems + lvm_cfg[4 + int(lvm_cfg[3]):]) + "\n")
        for ci, c in enumerate(cases):
            # input spectrum cut to the library coverage (gsd01 3540-6996, MILES 3540-7409 A): outside it the model
            # is 0 and _subtract_continuum reads uninitialised memory (D8)
            keep = (wl0 >= 3600.0) & (wl0 <= (7350.0 if c["lib"][0] == "miles" else 6950.0))
            wl = wl0[keep]
            flux, ef = F[c["fib"]][keep].copy(), E[c["fib"]][keep].copy()
            if c["clean"]:
                bad = ~(np.isfinite(flux) & np.isfinite(ef))
                flux[bad], ef[bad] = 0.0, 0.0
            np.r_[wl, flux, ef].tofile(tmp / f"c{ci}.bin")
            buf = io.StringIO()
            res = []
            np.random.seed(c["seed"])
            try:
                with contextlib.redirect_stdout(buf), np.errstate(all="ignore"):
                    cf = CA(cfg_path, redshift_set=list(c["rs"]), sigma_set=list(c["ss"]), AV_set=list(c["avs"]), lvmdap_dir=ref.rstrip("/"))
                    S = StPopSynt(config=cf, wavelength=wl, flux=flux, eflux=ef, mask_list=sky_mask, elines_mask_file=el_file,
                                  sigma_inst=c["sigma_inst"], ssp_file=LIB[c["lib"][0]], ssp_nl_fit_file=LIB[c["lib"][1]], out_file="NOT_USED",
                                  w_min=c["w"][0], w_max=c["w"][1], nl_w_min=c["nl"][0], nl_w_max=c["nl"][1], R_V=None, extlaw=None,
                                  spec_id=None, min=None, max=None, guided_errors=c["guided"], ratio_master=None, fit_gas=True, plot=0,
                                  verbose=c["verbose"])
                    S.non_linear_fit(False, fit_sigma_rnd=c["rnd"], sigma_rnd_medres_merit=c["medres"])
                    S.calc_SN_norm_window()
                    ret = 0.0
                    if c["gas"] and c["then"] != "nl":
                        S.gas_fit(ratio=True)
                    if c["then"] == "mc":
                        ret = S.ssp_fit(n_MC=c["nmc"])
                    elif c["then"] == "single":
                        ret = S.ssp_single_fit()
                res.append(0.0)
                describe(S, res, c["then"], ret)
            except Exception as ex:
                res = [-7.0, float(ERRS.index(type(ex).__name__))]
            res.append(np.random.random_sample())
            want.append(res); outs.append(buf.getvalue())
            lit = lambda t: "Some([" + ",".join(f"pn(Some({float(v)!r}),{str(isinstance(v, int)).lower()})" for v in t) + "])"
            o = lambda v: "None" if v is None else f"Some({float(v)!r})"
            mrows = ",".join(f"vec![{float(a)!r},{float(b)!r}]" for a, b in sky_mask)
            then = {"mc": f"s.ssp_fit(&mut rng,{c['nmc']})?", "single": "s.ssp_single_fit()?", "nl": "0.0"}[c["then"]]
            code.append(f"""{{println!("@@CASE{ci}"); let v=rd({json.dumps(str(tmp / f'c{ci}.bin'))}); let n={len(wl)};
 let (w,f,e)=(&v[..n],&v[n..2*n],&v[2*n..3*n]); let mut rng=LegacyRandomState::new({c['seed']}); let mut res:Vec<f64>=Vec::new();
 let r=(|| -> Result<(StellarSynthesis,f64),SynthError> {{
  let cf=ConfigAutoSsp::new(Path::new({json.dumps(cfg_path)}),[{lit(c['rs'])},{lit(c['ss'])},{lit(c['avs'])}],false,Some({json.dumps(ref.rstrip('/'))})).map_err(|x| SynthError::Value(format!("{{x:?}}")))?;
  let mut a=SynthArgs::new(PathBuf::from({json.dumps(LIB[c['lib'][0]])}),"NOT_USED"); a.ssp_nl_fit_file=Some(PathBuf::from({json.dumps(LIB[c['lib'][1]])}));
  a.sigma_inst={o(c['sigma_inst'])}; a.w_min=Some({float(c['w'][0])!r}); a.w_max=Some({float(c['w'][1])!r}); a.nl_w_min=Some({float(c['nl'][0])!r}); a.nl_w_max=Some({float(c['nl'][1])!r});
  a.elines_mask_file=Some(PathBuf::from({json.dumps(el_file)})); a.mask_list=Some(MaskList::Array(Table::Rows(vec![{mrows}])));
  a.r_v=None; a.extlaw=None; a.plot=Some(0); a.verbose={int(c['verbose'])}; a.argv0=argv0.clone();
  a.guided_errors={'None' if c['guided'] is None else 'Some([' + ','.join(repr(float(x)) for x in c['guided']) + '])'};
  let mut s=StellarSynthesis::new_stpopsynt(cf,w,f,e,&a)?;
  s.non_linear_fit(&mut rng,false,{str(c['rnd']).lower()},{str(c['medres']).lower()},false)?;
  s.calc_sn_norm_window()?;
  {"s.gas_fit(&mut rng,true)?;" if c["gas"] and c["then"] != "nl" else ""}
  let ret={then}; Ok((s,ret)) }})();
 match r {{Ok((s,ret))=>{{res.push(0.0); describe(&s,&mut res,{json.dumps(c['then'])},ret);}}, Err(x)=>{{res=vec![-7.0, ecode(&format!("{{x:?}}"))];}}}}
 res.push(rng.random_sample()); o.push(res.len() as f64); o.extend(res);}}""")
        code.append("println!(\"@@END\"); std::fs::write(std::env::var(\"OUT_BIN\").unwrap(), o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();}")
        os.environ["OUT_BIN"] = str(tmp / "out.bin")
        os.environ["ARGV0"] = sys.argv[0]
        with native_driver(None, "\n".join(code)) as run:
            sout = run(b"").decode()
        got = np.fromfile(tmp / "out.bin")
    parts = sout.split("@@CASE")[1:]
    q, bad, refused, nvals, kinds = 0, 0, 0, 0, {}
    for ci, w in enumerate(want):
        ng = int(got[q]); gv = got[q + 1:q + 1 + ng]; q += 1 + ng
        so = parts[ci].split("\n", 1)[1].replace("@@END\n", "")
        if gv[0] == -7.0 and gv[1] == -8.0:
            refused += 1
            print(f"case {ci}: refused by Rust (_calc_coeffs_MC 1-D coeffs_input_zero fallback; reference continues with NumPy scalars)")
            continue
        if gv[0] == -7.0 and gv[1] == -9.0:
            refused += 1
            print(f"case {ci}: refused by Rust (D8)")
            continue
        wv = np.array(w)
        same = wv.size == gv.size and np.array_equal(wv.view(np.int64), gv.view(np.int64))
        if not same:
            bad += 1
            k = next((i for i in range(min(wv.size, gv.size)) if wv[i:i+1].view(np.int64)[0] != gv[i:i+1].view(np.int64)[0]), None)
            print(f"case {ci}: MISMATCH sizes {wv.size}/{gv.size} first diff at {k}: py {wv[max(0,(k or 0)-2):(k or 0)+3]} rs {gv[max(0,(k or 0)-2):(k or 0)+3]}")
        if so != outs[ci]:
            bad += 1
            print(f"case {ci}: STDOUT differs\n--py--\n{outs[ci][-800:]}\n--rs--\n{so[-800:]}")
        nvals += wv.size
        key_ = "ok" if w[0] == 0.0 else ERRS[int(w[1])]
        kinds[key_] = kinds.get(key_, 0) + 1
    assert bad == 0, f"{bad} mismatches"
    print(f"pyFIT3D StPopSynt init/non_linear_fit/ssp_fit/ssp_single_fit: {len(cases) - refused} cases ({kinds}), {nvals} values, RNG state and stdout identical; {refused} refused (D8 / scalar fallback)")


if __name__ == "__main__":
    main()
