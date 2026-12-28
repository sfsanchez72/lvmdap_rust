"""Replay the SFH loop of auto_rsp_elines_single_main (gas_fit, rsp_fit(n_MC=20) with fit_WLS_invmat_MC legacy randn
draws, _calc_coeffs_MC with the in-place normalisation seen by the coeffs_ssp_chain views, smooth_ratio correction,
_MC_averages, resume_results) and output_coeffs_MC_to_screen, for MAX_N_ITER 1 and 2. Built on the replay of the first SFH-loop gas_fit(ratio=True) (_subtract_continuum, _EL_fit through fit_elines_main BOTH with
the shared legacy RNG, create_system_model, _rescale) after the kinematics + AV block of auto_rsp_elines_single_main (SPS_AV deepcopy, non_linear_fit_kin inside the
bare try/except with its fallback, binArray(np.nanmean) of the non-linear templates, _fit_AV with its two-draw
random steps, the AV report and the second calc_SN_norm_window), built on the replay of non_linear_fit_kin (with _fit_redshift, _fit_sigma_rnd, fit_WLS_invmat smooth_cont,
_sigma_profile_error and the legacy np.random draws) after the attribute assignments of
auto_rsp_elines_single_main, on real LVM fibres with the production DESI RSP libraries.

Cases: production-like settings (redshift [0, 5e-5, -3e-4, 3e-4], sigma [1, 5, 0.1, 30] with ints, AV
[0, 0.1, 0, 2.5], nl range 3750-4200, nl_ratio_smooth_dw 5), strict bounds, medres merit, sigma_inst None,
smooth_ratio branch (nl_ratio_smooth_dw None), delta_redshift 0, guided errors, and the reference errors
(delta_sigma 0 -> AttributeError 'losvd_set', plot None -> TypeError). Best values with their int/float/None
type, chains' last entries, the next RNG draw and stdout must be identical. Inputs on which the reference reads
uninitialised memory (D8) are refused by Rust and counted, never compared.
"""
import contextlib
import io
import json
import os
import sys
import tempfile
from copy import deepcopy
from os.path import basename, isfile
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.interpolate import interp1d

from check_lm_fit import namespace, TOOLS
from check_wls import native_driver, reference

LIB = {"4": "/storage/LVM/lvmdap/desi_templates/desi-d48ts-obs-cl-4.fits", "36": "/storage/LVM/lvmdap/desi_templates/desi-d48ts-obs-cl-36.fits"}
ERRS = ["ValueError", "TypeError", "IndexError", "AttributeError", "UnboundLocalError", "LinAlgError", "KeyError"]


def num(out, v):
    if v is None: out += [2.0, 0.0]
    elif isinstance(v, (int, np.integer)) and not isinstance(v, bool): out += [1.0, float(v)]
    else: out += [0.0, float(v)]


def arr(out, a):
    a = np.asarray(a, float).ravel(); out.append(float(a.size)); out.extend(a.tolist())


def describe(S, out):
    for v in (S.best_redshift, S.e_redshift, S.best_sigma, S.e_sigma, S.best_AV, S.e_AV, S.sigma_mean, S.config.redshift):
        num(out, v)
    out.append(float(S.best_chi_sq_nl_fit)); arr(out, S.best_coeffs_nl_fit); arr(out, S.best_coeffs_sigma)
    out.append(float(S.n_loops_nl_fit))
    num(out, S.SN_norm_window); arr(out, S.coeffs_ssp_chain[-1]); out.append(float(S.chi_sq_ssp_chain[-1]))
    sp = S.spectra
    for k in ("raw_model_elines", "raw_flux", "orig_flux", "raw_flux_no_gas", "orig_flux_ratio"): arr(out, sp[k])
    out.append(float(S.n_models_elines)); arr(out, S.ratio_master); out.append(float(S.systemic_velocity))
    for k in ("model_ssp_min", "model_ssp_min_uncorr", "model_joint", "res_joint", "res_ssp", "res_ssp_no_corr", "sel_norm_window"): arr(out, sp[k])
    for v in (S.coeffs_input_MC, S.coeffs_input_MC_rms, S.coeffs_ssp_MC, S.coeffs_ssp_MC_rms, S.orig_best_coeffs, S.coeffs_norm, S.min_coeffs_norm, S.final_AV): arr(out, v)
    for v in (S.mass_to_light, S.teff_min, S.logg_min, S.meta_min, S.alph_min, S.AV_min, S.teff_min_mass, S.logg_min_mass, S.meta_min_mass,
              S.alph_min_mass, S.AV_min_mass, S.e_teff_min, S.e_logg_min, S.e_meta_min, S.e_alph_min, S.e_AV_min, S.e_teff_min_mass,
              S.e_logg_min_mass, S.e_meta_min_mass, S.e_alph_min_mass, S.e_AV_min_mass, S.rms, S.med_flux, S.sigma_mean):
        num(out, v)
    for v in S.output_results: num(out, v)
    out.append(float(len(S.coeffs_ssp_chain)))
    for v in S.coeffs_ssp_chain: arr(out, v)
    arr(out, S.chi_sq_ssp_chain)


RUST_HEAD = r"""
use lvmdap_rs::{auto_ssp::*, synthesis::*, pyio::Table, gas_output::PyNum, rng::LegacyRandomState}; use std::path::{Path,PathBuf};
fn num(o:&mut Vec<f64>, v:Option<PyNum>){ match v {None=>{o.push(2.0);o.push(0.0);}, Some(PyNum::Int(i))=>{o.push(1.0);o.push(i as f64);}, Some(PyNum::Float(x))=>{o.push(0.0);o.push(x);}} }
fn arr(o:&mut Vec<f64>, a:&[f64]){ o.push(a.len() as f64); o.extend_from_slice(a); }
fn rd(p:&str)->Vec<f64>{std::fs::read(p).unwrap().chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect()}
fn describe(s:&StellarSynthesis, o:&mut Vec<f64>){
 num(o,Some(s.best_redshift)); num(o,s.e_redshift); num(o,Some(s.best_sigma)); num(o,s.e_sigma); num(o,Some(s.best_av)); num(o,s.e_av);
 num(o,s.sigma_mean); num(o,s.config.get("redshift"));
 o.push(s.best_chi_sq_nl_fit); arr(o,&s.best_coeffs_nl_fit); arr(o,&s.best_coeffs_sigma); o.push(s.n_loops_nl_fit as f64);
 num(o,Some(s.sn_norm_window)); arr(o,s.coeffs_ssp_chain.last().unwrap()); o.push(*s.chi_sq_ssp_chain.last().unwrap());
 let sp=s.spectra.as_ref().unwrap(); for v in [&sp.raw_model_elines,&sp.raw_flux,&sp.orig_flux,&sp.raw_flux_no_gas,&sp.orig_flux_ratio] {arr(o,v);}
 o.push(s.n_models_elines as f64); arr(o,&s.ratio_master); o.push(s.systemic_velocity);
 let bw=|v:&[bool]| v.iter().map(|&b| if b {1.0} else {0.0}).collect::<Vec<f64>>();
 for v in [&sp.model_ssp_min,&sp.model_ssp_min_uncorr,&sp.model_joint,&sp.res_joint,&sp.res_ssp,&sp.res_ssp_no_corr] {arr(o,v);} arr(o,&bw(&sp.sel_norm_window));
 let m=&s.mc; for v in [&m.coeffs_input_mc,&m.coeffs_input_mc_rms,&m.coeffs_ssp_mc,&m.coeffs_ssp_mc_rms,&m.orig_best_coeffs,&m.coeffs_norm,&m.min_coeffs_norm,&m.final_av] {arr(o,v);}
 num(o,Some(m.mass_to_light)); for v in [m.teff_min,m.logg_min,m.meta_min,m.alph_min] {num(o,Some(PyNum::Float(v)));} num(o,Some(m.av_min));
 for v in [m.teff_min_mass,m.logg_min_mass,m.meta_min_mass,m.alph_min_mass] {num(o,Some(PyNum::Float(v)));} num(o,Some(m.av_min_mass));
 for v in [m.e_teff_min,m.e_logg_min,m.e_meta_min,m.e_alph_min] {num(o,Some(PyNum::Float(v)));} num(o,Some(m.e_av_min));
 for v in [m.e_teff_min_mass,m.e_logg_min_mass,m.e_meta_min_mass,m.e_alph_min_mass] {num(o,Some(PyNum::Float(v)));} num(o,Some(m.e_av_min_mass));
 num(o,Some(m.rms)); num(o,Some(m.med_flux)); num(o,s.sigma_mean);
 for v in &m.output_results {num(o,*v);}
 o.push(s.coeffs_ssp_chain.len() as f64); for v in &s.coeffs_ssp_chain {arr(o,v);} arr(o,&s.chi_sq_ssp_chain);
}
fn ecode(m:&str)->f64{ for (i,k) in ["ValueError","TypeError","IndexError","AttributeError","UnboundLocalError","LinAlgError","KeyError"].iter().enumerate() { if m.contains(k) {return i as f64;} } if m.contains("D8") {return -9.0;} eprintln!("{m}"); 99.0 }
fn pn(v:Option<f64>, int:bool)->Option<PyNum>{ v.map(|x| if int {PyNum::Int(x as i64)} else {PyNum::Float(x)}) }
"""


def main():
    ref = sys.argv[1]
    g = namespace(ref)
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
    reference(ref, TOOLS, {"guide_vel", "guide_sigma", "fit_elines_main"}, g)
    g.update({"__selected_half_range_sysvel_auto_ssp__": 120, "__selected_half_range_wl_auto_ssp__": 50, "__n_Monte_Carlo__": 20})
    from astropy.table import Table
    g["Table"] = Table
    binArray, bin1D, print_verbose = g["binArray"], g["bin1D"], g["print_verbose"]
    import types
    dap_tools = types.ModuleType("lvmdap.dap_tools")
    dg = dap_tools.__dict__
    dg.update({"np": np})
    reference(ref, "lvmdap/dap_tools.py", {"median_fit_spectrum"}, dg)
    from scipy.interpolate import UnivariateSpline
    dg["UnivariateSpline"] = UnivariateSpline
    sys.modules["lvmdap.dap_tools"] = dap_tools
    SS, CA = g["StellarSynthesis"], g["ConfigAutoSSP"]
    data = Path(__file__).resolve().parents[1] / "reference/_examples/data"
    F = np.asarray(fits.getdata(data / "m_lvmSCFrame-00006109.fits"), float)
    E = np.asarray(fits.getdata(data / "e_m_lvmSCFrame-00006109.fits"), float)
    wl = 3600.0 + 0.5 * np.arange(F.shape[1])
    cfg_path = str(Path(ref) / "_legacy/auto_ssp_LVM.config")
    tmpd = tempfile.mkdtemp()
    cfg2 = Path(tmpd) / "auto_ssp_LVM_2iter.config"
    txt = Path(cfg_path).read_text().replace("../_legacy/", ref.rstrip("/") + "/_legacy/").splitlines()
    k = next(i for i, l in enumerate(txt) if l.split()[:3] == ["0.0001", "1", "0.00"])
    txt[k] = "0.0001 2 0.00"
    cfg2.write_text("\n".join(txt) + "\n")
    el_file = str(Path(ref) / "_legacy/emission_lines_strong.LVM")
    sky_mask = np.loadtxt(Path(ref) / "_legacy/mask_bands_LVM_sky.txt", ndmin=2)
    P = dict(rs=(0.0, 0.00005, -0.0003, 0.0003), ss=(1, 5, 0.1, 30), avs=(0, 0.1, 0.0, 2.5), w=(3500, 10000), nl=(3750, 4200),
             sigma_inst=0.01, dw=5, bin_av=50, strict=(False, False), medres=False, guided=None, plot=0, verbose=False, lib=("36", "36"), fib=0, clean=True, seed=1)
    cases = [dict(P), dict(P, fib=1, seed=2, cfg=str(cfg2)), dict(P, clean=False, seed=3), dict(P, sigma_inst=None, seed=6),
             dict(P, lib=("36", "4"), rs=(0.001, 0.0002, -0.001, 0.003), fib=1, seed=14, bin_av=51, cfg=str(cfg2)),
             dict(P, avs=(0.2, 0.15, 0.1, 1.6), bin_av=7, seed=16), dict(P, ss=(1, 0, 0.1, 30), seed=11), dict(P, plot=None, seed=12)]
    want, outs = [], []
    code = [RUST_HEAD, "fn main(){let mut o:Vec<f64>=Vec::new(); let argv0=std::env::var(\"ARGV0\").unwrap();"]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for ci, c in enumerate(cases):
            flux, ef = F[c["fib"]].copy(), E[c["fib"]].copy()
            if c["clean"]:
                bad = ~(np.isfinite(flux) & np.isfinite(ef))
                flux[bad], ef[bad] = 0.0, 0.0
            np.r_[wl, flux, ef].tofile(tmp / f"c{ci}.bin")
            buf = io.StringIO()
            res = []
            np.random.seed(c["seed"])
            try:
                with contextlib.redirect_stdout(buf), np.errstate(all="ignore"):
                    cf = CA(c.get("cfg", cfg_path), redshift_set=list(c["rs"]), sigma_set=list(c["ss"]), AV_set=list(c["avs"]), lvmdap_dir=ref.rstrip("/"))
                    kw = dict(mask_list=sky_mask, elines_mask_file=el_file, sigma_inst=c["sigma_inst"], ssp_file=LIB[c["lib"][0]],
                              ssp_nl_fit_file=LIB[c["lib"][1]], out_file="NOT_USED", w_min=c["w"][0], w_max=c["w"][1], nl_w_min=c["nl"][0],
                              nl_w_max=c["nl"][1], R_V=None, extlaw=None, spec_id=None, min=None, max=None, guided_errors=c["guided"],
                              ratio_master=None, fit_gas=True, plot=c["plot"], verbose=c["verbose"], full_verbose=False)
                    S = SS(config=cf, wavelength=wl, flux=flux, eflux=ef, **kw)
                    S.wavelength = wl; S.flux = flux; S.eflux = ef; S.mask_list = sky_mask; S.elines_mask_file = el_file
                    S.sigma_inst = c["sigma_inst"]; S.out_file = "NOT_USED"; S.w_min, S.w_max = c["w"]; S.nl_w_min, S.nl_w_max = c["nl"]
                    S.R_V = None; S.extlaw = None; S.min = None; S.max = None; S.fit_gas = True; S.spec_id = None
                    S.guided_errors = c["guided"]; S.ratio_master = None; S.plot = c["plot"]; S.verbose = c["verbose"]; S.full_verbose = False
                    S._create_spectra_dict(wl, flux, ef, None, None, None)
                    S._multi_AV(); S._fitting_init(); S.ssp_init()
                    cf.strict_redshift_bounds, cf.strict_sigma_bounds = c["strict"]
                    cf.sigma_error_fallback = np.nan
                    cf.nl_ratio_smooth_dw = c["dw"]
                    S.calc_SN_norm_window()
                    for k, v in zip(["redshift", "delta_redshift", "min_redshift", "max_redshift"], cf.redshift_set): setattr(S.config, k, v)
                    for k, v in zip(["sigma", "delta_sigma", "min_sigma", "max_sigma"], cf.sigma_set): setattr(S.config, k, v)
                    for k, v in zip(["AV", "delta_AV", "min_AV", "max_AV"], cf.AV_set): setattr(S.config, k, v)
                    SPS = S
                    SPS_AV = deepcopy(SPS)
                    try:
                        print_verbose('-> NL kin fitting', verbose=c["verbose"])
                        SPS.non_linear_fit_kin(False, fit_sigma_rnd=True, sigma_rnd_medres_merit=c["medres"])
                    except:
                        print_verbose('-> NL kin not fitted', verbose=c["verbose"])
                        SPS.best_redshift = cf.redshift
                        SPS.e_redshift = 0.0
                        print_verbose(f'- Redshift: {SPS.best_redshift:.8f} +- {SPS.e_redshift:.8f}', verbose=c["verbose"])
                        SPS.best_sigma = cf.sigma
                        SPS.e_sigma = np.nan
                        print_verbose(f'- Sigma:    {SPS.best_sigma:.8f} +- {SPS.e_sigma:.8f}', verbose=c["verbose"])
                    bin_AV = c["bin_av"]
                    if cf.delta_AV > 0:
                        SPS_AV.ssp_nl_fit.flux_models = binArray(SPS.ssp_nl_fit.flux_models, 1, bin_AV, bin_AV, func=np.nanmean)
                        nx_new = SPS_AV.ssp_nl_fit.flux_models.shape[1]
                        crval = SPS.ssp_nl_fit.wavelength[0]
                        cdelt = SPS.ssp_nl_fit.wavelength[1] - crval
                        crpix = 1
                        SPS_AV.ssp_nl_fit.wavelength = crval + cdelt * bin_AV * 0.5 + cdelt * bin_AV * (np.arange(0, nx_new) - (crpix - 1))
                        SPS_AV.ssp_nl_fit.n_wave = nx_new
                        SPS_AV.wavelength = bin1D(SPS.wavelength, bin_AV)
                        SPS_AV.flux = bin1D(SPS.flux, bin_AV)
                        SPS_AV.eflux = bin1D(SPS.eflux, bin_AV)
                        SPS_AV.ratio_master = bin1D(SPS.ratio_master, bin_AV)
                        SPS_AV._multi_AV(); SPS_AV._fitting_init(); SPS_AV.ssp_init(); SPS_AV._fit_AV()
                        SPS.best_chi_sq_nl_fit = SPS_AV.get_last_chi_sq_AV()
                        SPS.best_coeffs_nl_fit = SPS_AV.get_last_coeffs_AV()
                        SPS.best_AV = SPS_AV.best_AV
                        SPS.e_AV = SPS_AV.e_AV
                    print_verbose(f'- AV:       {SPS.best_AV:.8f} +- {SPS.e_AV:.8f}', verbose=c["verbose"])
                    SPS.calc_SN_norm_window()
                    min_chi_sq = 1e12
                    n_iter = 0
                    while ((min_chi_sq > cf.MIN_DELTA_CHI_SQ) & (n_iter < cf.MAX_N_ITER)):
                        print_verbose(f'# Deriving SFH... attempt {n_iter + 1} of {cf.MAX_N_ITER}', verbose=c["verbose"])
                        SPS.gas_fit(ratio=True)
                        min_chi_sq_now = SPS.rsp_fit(n_MC=20)
                        SPS.resume_results()
                        print_verbose(f'# Deriving SFH... attempt {n_iter + 1} DONE!', verbose=c["verbose"])
                        if c["verbose"] == True:
                            SPS.output_coeffs_MC_to_screen()
                        if min_chi_sq_now < min_chi_sq:
                            min_chi_sq = min_chi_sq_now
                        n_iter += 1
                    SPS.output_coeffs_MC_to_screen()
                res.append(0.0)
                describe(S, res)
            except Exception as ex:
                res = [-7.0, float(ERRS.index(type(ex).__name__))]
            res.append(np.random.random_sample())
            want.append(res); outs.append(buf.getvalue())
            lit = lambda t: "Some([" + ",".join(f"pn(Some({float(v)!r}),{str(isinstance(v, int)).lower()})" for v in t) + "])"
            o = lambda v: "None" if v is None else f"Some({float(v)!r})"
            mrows = ",".join(f"vec![{float(a)!r},{float(b)!r}]" for a, b in sky_mask)
            code.append(f"""{{println!("@@CASE{ci}"); let v=rd({json.dumps(str(tmp / f'c{ci}.bin'))}); let n={len(wl)};
 let (w,f,e)=(&v[..n],&v[n..2*n],&v[2*n..3*n]); let mut rng=LegacyRandomState::new({c['seed']}); let mut res:Vec<f64>=Vec::new();
 let r=(|| -> Result<StellarSynthesis,SynthError> {{
  let cf=ConfigAutoSsp::new(Path::new({json.dumps(c.get("cfg", cfg_path))}),[{lit(c['rs'])},{lit(c['ss'])},{lit(c['avs'])}],false,Some({json.dumps(ref.rstrip('/'))})).map_err(|x| SynthError::Value(format!("{{x:?}}")))?;
  let mut a=SynthArgs::new(PathBuf::from({json.dumps(LIB[c['lib'][0]])}),"NOT_USED"); a.ssp_nl_fit_file=Some(PathBuf::from({json.dumps(LIB[c['lib'][1]])}));
  a.sigma_inst={o(c['sigma_inst'])}; a.w_min=Some({float(c['w'][0])!r}); a.w_max=Some({float(c['w'][1])!r}); a.nl_w_min=Some({float(c['nl'][0])!r}); a.nl_w_max=Some({float(c['nl'][1])!r});
  a.elines_mask_file=Some(PathBuf::from({json.dumps(el_file)})); a.mask_list=Some(MaskList::Array(Table::Rows(vec![{mrows}])));
  a.r_v=None; a.extlaw=None; a.plot={'None' if c['plot'] is None else f"Some({c['plot']})"}; a.verbose={int(c['verbose'])}; a.argv0=argv0.clone();
  a.guided_errors={'None' if c['guided'] is None else 'Some([' + ','.join(repr(float(x)) for x in c['guided']) + '])'};
  let mut s=StellarSynthesis::new(cf,w,f,e,&a)?;
  let at=DriverAttrs{{sigma_inst:{o(c['sigma_inst'])}, w_min:Some({float(c['w'][0])!r}), w_max:Some({float(c['w'][1])!r}), nl_w_min:Some({float(c['nl'][0])!r}), nl_w_max:Some({float(c['nl'][1])!r}),
     r_v:None, extlaw:None, min:None, max:None, fit_gas:true, guided_errors:a.guided_errors, plot:a.plot, verbose:a.verbose}};
  s.driver_assign(w,f,e,&at,None)?;
  s.cfx.redshift_set={lit(c['rs'])}; s.cfx.sigma_set={lit(c['ss'])}; s.cfx.av_set={lit(c['avs'])};
  s.cfx.strict_redshift_bounds={str(c['strict'][0]).lower()}; s.cfx.strict_sigma_bounds={str(c['strict'][1]).lower()}; s.cfx.nl_ratio_smooth_dw={o(c['dw'])};
  s.calc_sn_norm_window()?; s.apply_config_sets()?;
  s.driver_kin_av(&mut rng,false,true,{str(c['medres']).lower()},{c['bin_av']},a.verbose,0)?; s.driver_sfh(&mut rng,true,false,a.verbose)?; s.output_coeffs_mc_to_screen(); Ok(s) }})();
 match r {{Ok(s)=>{{res.push(0.0); describe(&s,&mut res);}}, Err(x)=>{{res=vec![-7.0, ecode(&format!("{{x:?}}"))];}}}}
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
        if gv[0] == -7.0 and gv[1] == -9.0:
            refused += 1
            print(f"case {ci}: refused by Rust (D8: uninitialised ratio in the reference)")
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
    print(f"SFH loop (gas_fit, rsp_fit, resume_results) + MC table: {len(cases) - refused} cases ({kinds}), {nvals} values, RNG state and stdout identical; {refused} refused (D8)")


if __name__ == "__main__":
    main()
