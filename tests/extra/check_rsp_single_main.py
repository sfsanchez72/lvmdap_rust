"""Replay the pinned auto_rsp_elines_single_main(sps_class=StellarSynthesis, SPS_master=None) end to end on real
fibres (also through its auto_rsp_elines_rnd wrapper): valid spectra (kinematics, AV, SFH loop with rsp_fit or rsp_single_fit), below-cut spectra (SN_CUT,
CUT_MEDIAN_FLUX), guided errors, spec_id 0 and None, and the error paths."""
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
    num(out, S.SN_norm_window)
    for v in S.coeffs_ssp_chain: arr(out, v)
    arr(out, S.chi_sq_ssp_chain)
    num(out, getattr(S, 'best_Av', None)); num(out, getattr(S, 'e_Av', None))
    sp = S.spectra
    for k in ("raw_model_elines", "raw_flux", "orig_flux", "raw_flux_no_gas", "orig_flux_ratio"): arr(out, sp[k])
    out.append(float(S.n_models_elines)); arr(out, S.ratio_master); out.append(float(S.systemic_velocity))
    for k in ("model_ssp_min", "model_ssp_min_uncorr", "model_joint", "res_joint", "res_ssp", "res_ssp_no_corr", "sel_norm_window"): arr(out, sp[k])
    for v in (S.coeffs_input_MC, S.coeffs_input_MC_rms, S.coeffs_ssp_MC, S.coeffs_ssp_MC_rms, S.orig_best_coeffs, S.coeffs_norm, S.min_coeffs_norm, S.final_AV): arr(out, v)
    A = lambda k: getattr(S, k, None)
    for v in (S.mass_to_light, A("teff_min"), A("logg_min"), A("meta_min"), A("alph_min"), S.AV_min, A("teff_min_mass"), A("logg_min_mass"),
              A("meta_min_mass"), A("alph_min_mass"), S.AV_min_mass, A("e_teff_min"), A("e_logg_min"), A("e_meta_min"), A("e_alph_min"), S.e_AV_min,
              A("e_teff_min_mass"), A("e_logg_min_mass"), A("e_meta_min_mass"), A("e_alph_min_mass"), S.e_AV_min_mass, S.rms, S.med_flux, S.sigma_mean):
        num(out, v)
    for v in S.output_results: num(out, v)
    arr(out, S.spectra.get("model_min", np.zeros(0))); out.append(float(S.valid_flux))


RUST_HEAD = r"""
use lvmdap_rs::{auto_ssp::*, synthesis::*, pyio::Table, gas_output::PyNum, rng::LegacyRandomState}; use std::path::{Path,PathBuf};
fn num(o:&mut Vec<f64>, v:Option<PyNum>){ match v {None=>{o.push(2.0);o.push(0.0);}, Some(PyNum::Int(i))=>{o.push(1.0);o.push(i as f64);}, Some(PyNum::Float(x))=>{o.push(0.0);o.push(x);}} }
fn arr(o:&mut Vec<f64>, a:&[f64]){ o.push(a.len() as f64); o.extend_from_slice(a); }
fn rd(p:&str)->Vec<f64>{std::fs::read(p).unwrap().chunks_exact(8).map(|c| f64::from_ne_bytes(c.try_into().unwrap())).collect()}
fn describe(s:&StellarSynthesis, o:&mut Vec<f64>){
 num(o,Some(s.best_redshift)); num(o,s.e_redshift); num(o,Some(s.best_sigma)); num(o,s.e_sigma); num(o,Some(s.best_av)); num(o,s.e_av);
 num(o,s.sigma_mean); num(o,s.config.get("redshift"));
 o.push(s.best_chi_sq_nl_fit); arr(o,&s.best_coeffs_nl_fit); arr(o,&s.best_coeffs_sigma); o.push(s.n_loops_nl_fit as f64);
 num(o,Some(s.sn_norm_window)); for v in &s.coeffs_ssp_chain {arr(o,v);} arr(o,&s.chi_sq_ssp_chain); num(o,s.best_av_lc); num(o,s.e_av_lc);
 let sp=s.spectra.as_ref().unwrap(); for v in [&sp.raw_model_elines,&sp.raw_flux,&sp.orig_flux,&sp.raw_flux_no_gas,&sp.orig_flux_ratio] {arr(o,v);}
 o.push(s.n_models_elines as f64); arr(o,&s.ratio_master); o.push(s.systemic_velocity);
 let bw=|v:&[bool]| v.iter().map(|&b| if b {1.0} else {0.0}).collect::<Vec<f64>>();
 for v in [&sp.model_ssp_min,&sp.model_ssp_min_uncorr,&sp.model_joint,&sp.res_joint,&sp.res_ssp,&sp.res_ssp_no_corr] {arr(o,v);} arr(o,&bw(&sp.sel_norm_window));
 let m=&s.mc; for v in [&m.coeffs_input_mc,&m.coeffs_input_mc_rms,&m.coeffs_ssp_mc,&m.coeffs_ssp_mc_rms,&m.orig_best_coeffs,&m.coeffs_norm,&m.min_coeffs_norm,&m.final_av] {arr(o,v);}
 let av=|x:f64| if m.averaged {Some(PyNum::Float(x))} else {None};
 num(o,Some(m.mass_to_light)); for v in [m.teff_min,m.logg_min,m.meta_min,m.alph_min] {num(o,av(v));} num(o,Some(m.av_min));
 for v in [m.teff_min_mass,m.logg_min_mass,m.meta_min_mass,m.alph_min_mass] {num(o,av(v));} num(o,Some(m.av_min_mass));
 for v in [m.e_teff_min,m.e_logg_min,m.e_meta_min,m.e_alph_min] {num(o,av(v));} num(o,Some(m.e_av_min));
 for v in [m.e_teff_min_mass,m.e_logg_min_mass,m.e_meta_min_mass,m.e_alph_min_mass] {num(o,av(v));} num(o,Some(m.e_av_min_mass));
 num(o,Some(m.rms)); num(o,Some(m.med_flux)); num(o,s.sigma_mean);
 for v in &m.output_results {num(o,*v);}
 arr(o,&sp.model_min); o.push(s.valid_flux as f64);
}
fn ecode(m:&str)->f64{ for (i,k) in ["ValueError","TypeError","IndexError","AttributeError","UnboundLocalError","LinAlgError","KeyError"].iter().enumerate() { if m.contains(k) {return i as f64;} } if m.contains("D8") {return -9.0;} eprintln!("{m}"); 99.0 }
fn pn(v:Option<f64>, int:bool)->Option<PyNum>{ v.map(|x| if int {PyNum::Int(x as i64)} else {PyNum::Float(x)}) }
"""



def master_code(c, ci, tmp):
    mst = c.get("master")
    if not mst:
        return ""
    rs2 = mst.get("rs", c["rs"])
    lit = lambda v: f"Some(pn(Some({float(v)!r}),{str(isinstance(v, int)).lower()}).unwrap())"
    mask = {"array": "Some(MaskList::Array(Table::Rows(vec![vec![5570.0,5590.0],vec![6290.0,6310.0],vec![6860.0,6920.0]])))",
            "file": "Some(MaskList::File(PathBuf::from(" + json.dumps(str(Path(c["ref"]) / "_legacy/mask_bands_LVM_sky.txt")) + ")))"}.get(
        mst.get("mask"), "a.mask_list.clone()")
    fn = "auto_rsp_elines_rnd_master" if c.get("wrapper") else "auto_rsp_elines_single_main_master"
    return (f"""let m2=rd({json.dumps(str(tmp / f'm{ci}.bin'))}); let (f2,e2)=(&m2[..n],&m2[n..]); let mut a2=a.clone();
  a2.sn_cut={float(mst.get('sn_cut', c['sn_cut']))!r}; a2.verbose={int(mst.get('verbose', c['verbose']))}; a2.mask_list={mask};
  a2.redshift_set=[{','.join(lit(x) for x in rs2)}];
  {fn}(&mut rng,&mut s,w,f2,e2,&a2)?;""")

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
    import itertools
    g.update({"__verbose__": 0, "itertools": itertools, "io": io, "os": os, "sys": sys})
    reference(ref, "lvmdap/modelling/auto_rsp_tools.py", {"auto_rsp_elines_single_main", "auto_rsp_elines_rnd"}, g)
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
    from astropy.table import vstack as tab_vstack
    WIDES = []
    tg0 = {"np": np}
    reference(ref, "lvmdap/dap_tools.py", {"eline"}, tg0)
    tg = {"np": np, "Table": Table, "tab_vstack": tab_vstack, "eline": tg0["eline"], "CCF_COLUMNS": ('ccf_vel', 'e_ccf_vel', 'ccf_disp', 'e_ccf_disp', 'ccf_peak', 'ccf_valid')}
    reference(ref, "lvmdap/dap_core.py", {"combine_elines_wide_tables", "create_elines_model_el", "create_elines_model_pm", "create_rsp_table", "create_coeffs_table", "create_elines_table", "create_elines_table_EL", "create_elines_wide_table", "create_elines_wide_table_EL"}, tg)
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
    P.update(single=False, spec_id=None, sn_cut=2, ref=ref)
    cases = [dict(P), dict(P, fib=1, seed=2, cfg=str(cfg2)), dict(P, sn_cut=1e9, seed=3), dict(P, fib=1, sn_cut=1e9, clean=False, seed=4),
             dict(P, single=True, seed=5), dict(P, single=True, fib=1, cfg=str(cfg2), seed=6), dict(P, spec_id=0, seed=7),
             dict(P, guided=(0.0001, 3.0, 0.05), seed=8), dict(P, nl=(None, None), seed=9), dict(P, lib=("4", "36"), sigma_inst=None, seed=10),
             dict(P, plot=None, seed=11), dict(P, ss=(1, 0, 0.1, 30), seed=12), dict(P, nl=(3750, 3751), seed=13),
             dict(P, verbose=True, seed=14), dict(P, verbose=True, sn_cut=1e9, fib=1, seed=15), dict(P, verbose=True, single=True, seed=16),
             dict(P, wrapper=True, verbose=True, seed=17), dict(P, wrapper=True, fib=1, sn_cut=1e9, verbose=True, seed=18),
             dict(P, wrapper=True, lib=("4", "36"), sigma_inst=None, seed=19),
             dict(P, master=dict(fib=1), seed=20), dict(P, master=dict(fib=1, sn_cut=1e9), seed=21),
             dict(P, master=dict(fib=0, sn_cut=1e9, mask="array"), sn_cut=1e9, seed=22),
             dict(P, master=dict(fib=1, mask="array", rs=(0.0001, 0.00002, -0.0002, 0.0004)), seed=23),
             dict(P, wrapper=True, master=dict(fib=1, verbose=True), seed=24),
             dict(P, master=dict(fib=1, mask="file", sn_cut=1e9, verbose=True), seed=25)]
    want, outs = [], []
    SNS = []
    code = [RUST_HEAD, "fn main(){let mut o:Vec<f64>=Vec::new(); let mut wides_all: Vec<lvmdap_rs::dap_tables::WideTable> = Vec::new(); let argv0=std::env::var(\"ARGV0\").unwrap();"]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for ci, c in enumerate(cases):
            flux, ef = F[c["fib"]].copy(), E[c["fib"]].copy()
            if c["clean"]:
                bad = ~(np.isfinite(flux) & np.isfinite(ef))
                flux[bad], ef[bad] = 0.0, 0.0
            np.r_[wl, flux, ef].tofile(tmp / f"c{ci}.bin")
            mst = c.get("master")
            if mst:
                f2, e2 = F[mst["fib"]].copy(), E[mst["fib"]].copy()
                b2 = ~(np.isfinite(f2) & np.isfinite(e2)); f2[b2], e2[b2] = 0.0, 0.0
                # the spectrum the master refits: the second fibre scaled by 0.9 (a different spectrum on both fibres)
                f2 = 0.9 * f2
                np.r_[f2, e2].tofile(tmp / f"m{ci}.bin")
                mask2 = {"array": np.array([[5570.0, 5590.0], [6290.0, 6310.0], [6860.0, 6920.0]]),
                         "file": str(Path(ref) / "_legacy/mask_bands_LVM_sky.txt")}.get(mst.get("mask"), sky_mask)
            buf = io.StringIO()
            res = []
            np.random.seed(c["seed"])
            try:
                with contextlib.redirect_stdout(buf), np.errstate(all="ignore"):
                    if c.get("wrapper"):
                        cf, S = g["auto_rsp_elines_rnd"](wl, flux, ef, LIB[c["lib"][0]], ci, config_file=c.get("cfg", cfg_path),
                            ssp_nl_fit_file=LIB[c["lib"][1]], sigma_inst=c["sigma_inst"], mask_list=sky_mask, elines_mask_file=el_file,
                            w_min=c["w"][0], w_max=c["w"][1], nl_w_min=c["nl"][0], nl_w_max=c["nl"][1], fit_gas=True,
                            input_redshift=c["rs"][0], delta_redshift=c["rs"][1], min_redshift=c["rs"][2], max_redshift=c["rs"][3],
                            input_sigma=c["ss"][0], delta_sigma=c["ss"][1], min_sigma=c["ss"][2], max_sigma=c["ss"][3],
                            input_AV=c["avs"][0], delta_AV=c["avs"][1], min_AV=c["avs"][2], max_AV=c["avs"][3],
                            plot=c["plot"], ratio=True, y_ratio=None, fit_sigma_rnd=True, SPS_master=None, bin_AV=c["bin_av"],
                            SN_CUT=c["sn_cut"], verbose=c["verbose"], full_verbose=False, strict_redshift_bounds=c["strict"][0],
                            strict_sigma_bounds=c["strict"][1], nl_ratio_smooth_dw=c["dw"], lvmdap_dir=ref.rstrip("/"))
                    else:
                      cf, S = g["auto_rsp_elines_single_main"](wl, flux, ef, LIB[c["lib"][0]], c.get("cfg", cfg_path), "NOT_USED",
                        ssp_nl_fit_file=LIB[c["lib"][1]], sigma_inst=c["sigma_inst"], mask_list=sky_mask, elines_mask_file=el_file,
                        w_min=c["w"][0], w_max=c["w"][1], nl_w_min=c["nl"][0], nl_w_max=c["nl"][1],
                        input_redshift=c["rs"][0], delta_redshift=c["rs"][1], min_redshift=c["rs"][2], max_redshift=c["rs"][3],
                        input_sigma=c["ss"][0], delta_sigma=c["ss"][1], min_sigma=c["ss"][2], max_sigma=c["ss"][3],
                        input_AV=c["avs"][0], delta_AV=c["avs"][1], min_AV=c["avs"][2], max_AV=c["avs"][3],
                        R_V=None, extlaw=None, plot=c["plot"], single_ssp=c["single"], ratio=True, spec_id=c["spec_id"], y_ratio=None,
                        guided_errors=c["guided"], fit_sigma_rnd=True, fit_gas=True, losvd_rnd_medres_merit=c["medres"],
                        verbose=c["verbose"], full_verbose=False, sps_class=SS, SPS_master=None, bin_AV=c["bin_av"], SN_CUT=c["sn_cut"],
                        strict_redshift_bounds=c["strict"][0], strict_sigma_bounds=c["strict"][1], nl_ratio_smooth_dw=c["dw"],
                        lvmdap_dir=ref.rstrip("/"))
                    assert cf is S.config
                    if mst:
                        rs2 = mst.get("rs", c["rs"])
                        kw2 = dict(ssp_nl_fit_file=LIB[c["lib"][1]], sigma_inst=c["sigma_inst"], mask_list=mask2, elines_mask_file=el_file,
                                   w_min=c["w"][0], w_max=c["w"][1], nl_w_min=c["nl"][0], nl_w_max=c["nl"][1],
                                   input_redshift=rs2[0], delta_redshift=rs2[1], min_redshift=rs2[2], max_redshift=rs2[3],
                                   input_sigma=c["ss"][0], delta_sigma=c["ss"][1], min_sigma=c["ss"][2], max_sigma=c["ss"][3],
                                   input_AV=c["avs"][0], delta_AV=c["avs"][1], min_AV=c["avs"][2], max_AV=c["avs"][3],
                                   plot=c["plot"], ratio=True, y_ratio=None, fit_sigma_rnd=True, bin_AV=c["bin_av"],
                                   SN_CUT=mst.get("sn_cut", c["sn_cut"]), verbose=mst.get("verbose", c["verbose"]), full_verbose=False,
                                   strict_redshift_bounds=c["strict"][0], strict_sigma_bounds=c["strict"][1], nl_ratio_smooth_dw=c["dw"],
                                   lvmdap_dir=ref.rstrip("/"), SPS_master=S)
                        if c.get("wrapper"):
                            cf2, S2 = g["auto_rsp_elines_rnd"](wl, f2, e2, LIB[c["lib"][0]], ci, config_file=c.get("cfg", cfg_path), fit_gas=True, **kw2)
                        else:
                            cf2, S2 = g["auto_rsp_elines_single_main"](wl, f2, e2, LIB[c["lib"][0]], c.get("cfg", cfg_path), "NOT_USED",
                                R_V=None, extlaw=None, single_ssp=c["single"], spec_id=c["spec_id"], guided_errors=c["guided"],
                                fit_gas=True, losvd_rnd_medres_merit=c["medres"], sps_class=SS, **kw2)
                        assert S2 is S and cf2 is S.config
                    chi_keep = 0.0
                res.append(0.0); res.append(chi_keep)
                describe(S, res)
                # output_return / output_coeffs_MC_return (the dap_core RSP and COEFFS table sources)
                try:
                    rc, ab = S.output_return()
                    buf.write(f"@@RSP {rc}|{','.join(ab)}\n")
                except AttributeError:
                    buf.write("@@RSP-ERR\n")
                try:
                    cc, tb = S.output_coeffs_MC_return()
                    tb = np.atleast_2d(tb)
                    res.extend(tb.ravel().tolist()); res.append(float(tb.shape[0]))
                    buf.write(f"@@CC {cc}\n")
                except (IndexError, TypeError, AttributeError):
                    res.append(-5.0)
                # output_coeffs_MC / output (+ _print_header): the standalone drivers' text files
                pc, ps = tmp / f"py_coeffs{ci}.txt", tmp / f"py_sum{ci}.txt"
                try:
                    with contextlib.redirect_stdout(buf), np.errstate(all="ignore"):
                        S.output_coeffs_MC(filename=str(pc), write_header=True)
                        S.output(filename=str(ps), write_header=True, block_plot=False)
                        S.output(filename=str(ps), write_header=False, block_plot=False)
                except (AttributeError, IndexError, TypeError):
                    buf.write("@@OUT-ERR\n")
                for fp in (pc, ps):
                    buf.write("@@FILE\n" + (fp.read_text() if fp.exists() else "") )
                # dap_core.create_rsp_table / create_coeffs_table (before rsp_model, which resets sel_norm_window)
                ccf_ = None if ci % 3 == 0 else dict(zip(tg["CCF_COLUMNS"], (12.25 + ci, 0.7, 88.1, 1.9, 0.43, (0, 1, 3)[ci % 3])))
                try:
                    tr = tg["create_rsp_table"](100 + ci, S, ccf_)
                    res.append(float(len(tr.colnames))); res.append(float(tr["id_fib"][0]))
                    res.extend(float(tr[k][0]) for k in tr.colnames[1:])
                    res.extend(0.0 if tr[k].dtype.kind == "f" else 1.0 for k in tr.colnames)
                    buf.write("@@RSPT " + ",".join(tr.colnames) + "\n")
                except (ValueError, AttributeError):
                    res.append(-6.0)
                try:
                    tc = tg["create_coeffs_table"](100 + ci, S)
                    res.append(float(len(tc))); res.extend(float(x) for k in tc.colnames for x in tc[k])
                    buf.write("@@CT " + ",".join(tc.colnames) + "\n")
                except (ValueError, IndexError, TypeError, AttributeError):
                    res.append(-6.0)
                # dap_core emission-line tables (long and wide; from SPS and from the first system's EL)
                el0 = S.config.systems[0]["EL"] if S.config.systems else None
                for fn_, arg_ in (("create_elines_table", S), ("create_elines_table_EL", el0)):
                    try:
                        te = tg[fn_](100 + ci, arg_)
                        res.append(float(len(te))); res.extend(float(x) for x in te["id_fib"])
                        for k in te.colnames[2:]:
                            res.extend(float(x) for x in te[k])
                        buf.write(f"@@EL {','.join(te.colnames)}|{','.join(str(x) for x in te['model'])}\n")
                    except (AttributeError, IndexError, ValueError, TypeError):
                        res.append(-6.0)
                for fn_, arg_ in (("create_elines_wide_table", S), ("create_elines_wide_table_EL", el0)):
                    try:
                        tw = tg[fn_](100 + ci, arg_)
                        res.append(float(tw["id"][0])); res.extend(float(tw[k][0]) for k in tw.colnames[1:])
                        buf.write(f"@@WIDE {','.join(tw.colnames)}\n")
                        if fn_ == "create_elines_wide_table":
                            WIDES.append(tw)
                    except (AttributeError, IndexError, ValueError, TypeError):
                        res.append(-6.0)
                # rsp_model with supplied coefficients (list on even cases, array on odd ones)
                nm_ = S.models.n_models
                cin = (0.37 + 0.11 * np.arange(nm_)) / nm_
                with contextlib.redirect_stdout(buf), np.errstate(all="ignore"):
                    rv = S.rsp_model(cin.tolist() if ci % 2 == 0 else cin)
                sp_ = S.spectra
                res.append(float(rv))
                for key_ in ("model_ssp_min", "model_ssp_min_uncorr", "model_min"):
                    res.extend(np.asarray(sp_[key_], float).tolist())
                res.extend(np.asarray(sp_["sel_norm_window"], float).tolist())
            except Exception as ex:
                res = [-7.0, float(ERRS.index(type(ex).__name__))]
            res.append(np.random.random_sample())
            want.append(res); outs.append(buf.getvalue())
            lit = lambda t: "Some([" + ",".join(f"pn(Some({float(v)!r}),{str(isinstance(v, int)).lower()})" for v in t) + "])"
            o = lambda v: "None" if v is None else f"Some({float(v)!r})"
            mrows = ",".join(f"vec![{float(a)!r},{float(b)!r}]" for a, b in sky_mask)
            code.append(f"""{{println!("@@CASE{ci}"); let v=rd({json.dumps(str(tmp / f'c{ci}.bin'))}); let n={len(wl)};
 let (w,f,e)=(&v[..n],&v[n..2*n],&v[2*n..3*n]); let mut rng=LegacyRandomState::new({c['seed']}); let mut res:Vec<f64>=Vec::new();
 let r=(|| -> Result<(StellarSynthesis,f64),SynthError> {{
  let mut a=RspSingleArgs::new(PathBuf::from({json.dumps(LIB[c['lib'][0]])}),PathBuf::from({json.dumps(c.get("cfg", cfg_path))}),"NOT_USED");
  a.ssp_nl_fit_file=Some(PathBuf::from({json.dumps(LIB[c['lib'][1]])})); a.sigma_inst={o(c['sigma_inst'])};
  a.w_min=Some({float(c['w'][0])!r}); a.w_max=Some({float(c['w'][1])!r}); a.nl_w_min={o(c['nl'][0])}; a.nl_w_max={o(c['nl'][1])};
  a.elines_mask_file=Some(PathBuf::from({json.dumps(el_file)})); a.mask_list=Some(MaskList::Array(Table::Rows(vec![{mrows}])));
  a.redshift_set={lit(c['rs'])}.unwrap(); a.sigma_set={lit(c['ss'])}.unwrap(); a.av_set={lit(c['avs'])}.unwrap();
  a.plot={'None' if c['plot'] is None else f"Some({c['plot']})"}; a.single_ssp={str(c['single']).lower()}; a.spec_id={'None' if c['spec_id'] is None else f"Some({c['spec_id']})"};
  a.guided_errors={'None' if c['guided'] is None else 'Some([' + ','.join(repr(float(x)) for x in c['guided']) + '])'};
  a.losvd_rnd_medres_merit={str(c['medres']).lower()}; a.verbose={int(c['verbose'])}; a.bin_av={c['bin_av']}; a.sn_cut={float(c['sn_cut'])!r};
  a.strict_redshift_bounds={str(c['strict'][0]).lower()}; a.strict_sigma_bounds={str(c['strict'][1]).lower()}; a.nl_ratio_smooth_dw={o(c['dw'])};
  a.lvmdap_dir=Some({json.dumps(ref.rstrip('/'))}.to_string()); a.argv0=argv0.clone();
  #[allow(unused_mut)] let mut s={'auto_rsp_elines_rnd' if c.get('wrapper') else 'auto_rsp_elines_single_main'}(&mut rng,w,f,e,&a)?;
  {master_code(c, ci, tmp)}
  Ok((s,0.0)) }})();
 match r {{Ok((mut s,chi))=>{{res.push(0.0); res.push(chi); describe(&s,&mut res);
   match s.output_return() {{ Ok((c,v))=>println!("@@RSP {{c}}|{{}}", v.join(",")), Err(_)=>println!("@@RSP-ERR") }}
   match s.output_coeffs_mc_return() {{ Ok((c,t))=>{{ for r in &t {{ res.extend(r.iter().copied()); }} res.push(t.len() as f64); println!("@@CC {{c}}"); }}, Err(_)=>res.push(-5.0) }}
   let (pc,ps)=(PathBuf::from({json.dumps(str(tmp / f'rs_coeffs{ci}.txt'))}),PathBuf::from({json.dumps(str(tmp / f'rs_sum{ci}.txt'))}));
   let w=(|| -> Result<(),SynthError> {{ s.output_coeffs_mc(&pc,true)?; s.output(&ps,true)?; s.output(&ps,false)?; Ok(()) }})();
   if w.is_err() {{ println!("@@OUT-ERR"); }}
   for fp in [&pc,&ps] {{ print!("@@FILE\n{{}}", std::fs::read_to_string(fp).unwrap_or_default()); }}
   let cv=[PyNum::Float(12.25+{ci} as f64),PyNum::Float(0.7),PyNum::Float(88.1),PyNum::Float(1.9),PyNum::Float(0.43),PyNum::Int([0,1,3][{ci}%3])];
   match lvmdap_rs::dap_tables::create_rsp_table(100+{ci}, &s, if {ci}%3==0 {{None}} else {{Some(&cv)}}) {{
     Ok(t)=>{{ res.push(t.names.len() as f64); res.push(t.id_fib as f64); res.extend(t.values.iter().copied()); res.extend(t.ccf.iter().map(|c| c.f()));
              res.push(1.0); res.extend(std::iter::repeat(0.0).take(t.values.len())); res.extend(t.ccf.iter().map(|c| match c {{PyNum::Int(_)=>1.0, _=>0.0}}));
              println!("@@RSPT {{}}", t.names.join(",")); }}, Err(_)=>res.push(-6.0) }}
   match lvmdap_rs::dap_tables::create_coeffs_table(100+{ci}, &s) {{
     Ok(t)=>{{ res.push(t.rsp.len() as f64); res.extend(std::iter::repeat(t.id_fib as f64).take(t.rsp.len())); res.extend(t.rsp.iter().map(|&x| x as f64));
              for j in 0..10 {{ res.extend(t.rows.iter().map(|r| r[j])); }} println!("@@CT {{}}", t.names.join(",")); }}, Err(_)=>res.push(-6.0) }}
   {{ use lvmdap_rs::dap_tables::*;
     let el0 = s.systems_el.first().and_then(|e| e.as_ref());
     let longs = [create_elines_table(100+{ci}, &s), match el0 {{ Some(e)=>create_elines_table_el(100+{ci}, e), None=>Err(SynthError::Value("AttributeError".into())) }}];
     for r in longs {{ match r {{ Ok(t)=>{{ res.push(t.id_fib.len() as f64); res.extend(t.id_fib.iter().map(|&x| x as f64));
         for j in 0..7 {{ res.extend(t.values.iter().map(|v| v[j])); }} println!("@@EL {{}}|{{}}", t.names.join(","), t.model.join(",")); }}, Err(_)=>res.push(-6.0) }} }}
     let wides = [create_elines_wide_table(100+{ci}, &s), match el0 {{ Some(e)=>create_elines_wide_table_el(100+{ci}, e), None=>Err(SynthError::Value("AttributeError".into())) }}];
     if let Ok(t) = &wides[0] {{ wides_all.push(t.clone()); }}
     for r in wides {{ match r {{ Ok(t)=>{{ res.push(t.id as f64); res.extend(t.values.iter().copied()); println!("@@WIDE {{}}", t.names.join(",")); }}, Err(_)=>res.push(-6.0) }} }} }}
   let nm=s.models.n_models; let cin:Vec<f64>=(0..nm).map(|k| (0.37+0.11*k as f64)/nm as f64).collect();
   match s.rsp_model(&cin) {{ Ok(rv)=>{{ res.push(rv as f64); let sp=s.spectra.as_ref().unwrap();
     for v in [&sp.model_ssp_min,&sp.model_ssp_min_uncorr,&sp.model_min] {{ res.extend(v.iter().copied()); }}
     res.extend(sp.sel_norm_window.iter().map(|&b| if b {{1.0}} else {{0.0}})); }}, Err(x)=>{{ res.push(-8.0); eprintln!("rsp_model {{x:?}}"); }} }} }}, Err(x)=>{{res=vec![-7.0, ecode(&format!("{{x:?}}"))];}}}}
 res.push(rng.random_sample()); o.push(res.len() as f64); o.extend(res);}}""")
        code.append("println!(\"@@END\"); { let c=lvmdap_rs::dap_tables::combine_elines_wide_tables(&wides_all); println!(\"@@COMB {}|{}|{}\", c.names.join(\",\"), c.ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(\",\"), c.rows.iter().flat_map(|r| r.iter().map(|&v| lvmdap_rs::npcompat::py_repr_f64(v))).collect::<Vec<_>>().join(\",\")); }");
        np.asarray(wl, float).tofile(tmp / "wl.bin")
        os.environ["WL_BIN"] = str(tmp / "wl.bin"); os.environ["MOD_BIN"] = str(tmp / "mod.bin")
        code.append("""println!("@@MODELS"); { use lvmdap_rs::dap_tables::*; let c=combine_elines_wide_tables(&wides_all); let wl=rd(&std::env::var("WL_BIN").unwrap());
  let cols=c.columns(); let mut m:Vec<f64>=Vec::new();
  match create_elines_model_el(&wl,&c.names,&cols,c.ids.len(),1.0,true) { Ok(v)=>{ for r in &v { m.extend(r.iter().copied()); } }, Err(x)=>println!("ERR {x:?}") }
  let pm:Vec<String>=c.names.iter().map(|n| if n=="id" { n.clone() } else { let (p,w)=n.rsplit_once('_').unwrap(); format!("{p}_L_{w}_pm") }).collect();
  match create_elines_model_pm(&wl,&pm,&cols,c.ids.len(),2.354,true) { Ok(v)=>{ for r in &v { m.extend(r.iter().copied()); } }, Err(x)=>println!("ERR {x:?}") }
  let mut pm2=pm.clone(); if let Some(k)=pm2.iter().position(|n| n.starts_with("disp_")) { pm2[k]=format!("x{}", pm2[k]); }
  match create_elines_model_pm(&wl,&pm2,&cols,c.ids.len(),2.354,false) { Ok(_)=>println!("pm2 ok"), Err(SynthError::Value(x)) if x.starts_with("KeyError")=>println!("pm2 KeyError {x}"), Err(x)=>println!("pm2 {x:?}") }
  std::fs::write(std::env::var("MOD_BIN").unwrap(), m.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap(); }""")
        code.append("std::fs::write(std::env::var(\"OUT_BIN\").unwrap(), o.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>()).unwrap();}")
        os.environ["OUT_BIN"] = str(tmp / "out.bin")
        os.environ["ARGV0"] = sys.argv[0]
        with native_driver(None, "\n".join(code)) as run:
            sout = run(b"").decode()
        got = np.fromfile(tmp / "out.bin")
        got_mod = np.fromfile(tmp / "mod.bin")
    parts = sout.split("@@CASE")[1:]
    q, bad, refused, nvals, kinds = 0, 0, 0, 0, {}
    for ci, w in enumerate(want):
        ng = int(got[q]); gv = got[q + 1:q + 1 + ng]; q += 1 + ng
        so = parts[ci].split("\n", 1)[1].split("@@END\n")[0]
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
    comb = tg["combine_elines_wide_tables"](WIDES)
    exp_comb = "@@COMB " + ",".join(comb.colnames) + "|" + ",".join(str(int(x)) for x in comb["id"]) + "|" + ",".join(repr(float(comb[k][r])) for r in range(len(comb)) for k in comb.colnames[1:])
    mbuf = io.StringIO()
    with contextlib.redirect_stdout(mbuf), np.errstate(all="ignore"):
        exp_mod = [tg["create_elines_model_el"](wl, comb, dap_fwhm=1.0, verbose=True)]
        tpm = comb.copy()
        tpm.rename_columns([k for k in tpm.colnames if k != "id"], ["%s_L_%s_pm" % tuple(k.rsplit("_", 1)) for k in tpm.colnames if k != "id"])
        exp_mod.append(tg["create_elines_model_pm"](wl, tpm, dap_fwhm=2.354, verbose=True))
        dk = next(k for k in tpm.colnames if k.startswith("disp_"))
        tpm.rename_column(dk, "x" + dk)
        try:
            tg["create_elines_model_pm"](wl, tpm, dap_fwhm=2.354, verbose=False); print("pm2 ok")
        except KeyError as kex:
            print(f"pm2 KeyError KeyError: {kex}")
    exp_mod = np.concatenate([np.asarray(x, float).ravel() for x in exp_mod])
    rs_models = sout.split("@@MODELS\n", 1)[1] if "@@MODELS\n" in sout else ""
    if exp_mod.size != got_mod.size or not np.array_equal(exp_mod.view(np.int64), got_mod.view(np.int64)) or rs_models != mbuf.getvalue():
        bad += 1
        print(f"create_elines_model_el/pm differ: sizes {exp_mod.size}/{got_mod.size}\n--py--\n{mbuf.getvalue()}\n--rs--\n{rs_models}")
    else:
        print(f"create_elines_model_el/_pm on the combined real-fibre table: {exp_mod.size} values and stdout identical (KeyError path included)")
    got_comb = next((l for l in sout.split("\n") if l.startswith("@@COMB ")), None)
    if got_comb != exp_comb:
        bad += 1
        print(f"combine_elines_wide_tables differs:\n--py-- {exp_comb[:600]}\n--rs-- {(got_comb or '')[:600]}")
    else:
        print(f"combine_elines_wide_tables: {len(comb)} real-fibre wide rows, {len(comb.colnames)} columns identical")
    assert bad == 0, f"{bad} mismatches"
    n_rsp = sum("@@RSP " in o for o in outs)
    n_files = sum(o.count("@@FILE\n# (1) MIN_CHISQ") for o in outs)
    print(f"output_return rows compared: {n_rsp}; output files with header and rows compared: {n_files}")
    print(f"tables built and compared: RSP {sum('@@RSPT ' in o for o in outs)}, COEFFS {sum('@@CT ' in o for o in outs)}, "
          f"long elines {sum(o.count('@@EL ') for o in outs)}, wide elines {sum(o.count('@@WIDE ') for o in outs)}")
    print(f"auto_rsp_elines_single_main end to end (+ output_return, output_coeffs_MC_return, output_coeffs_MC, output, _print_header, rsp_model, dap_core.create_rsp_table/create_coeffs_table/create_elines_table(_EL)/create_elines_wide_table(_EL)): {len(cases) - refused} cases ({kinds}), {nvals} values, RNG state and stdout identical; {refused} refused (D8)")


if __name__ == "__main__":
    main()
